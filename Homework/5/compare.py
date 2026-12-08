"""Compare an independent OpenCV pair with tracks from the full video map."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


REFERENCE = "000240.jpg"
CAR = np.array([
    [102, 221], [155, 179], [255, 157], [331, 188],
    [350, 251], [397, 324], [531, 426], [530, 504],
    [225, 601], [188, 545], [153, 394], [107, 283],
], dtype=np.float32)
# Hand-traced silhouettes in the rectified images, used only for the cloud display.
TRUCK_SILHOUETTES = {
    "000270.jpg": [(160, 225), (192, 170), (270, 147), (356, 151), (405, 177),
                   (437, 237), (421, 324), (467, 418), (504, 445), (535, 595),
                   (124, 639), (116, 564), (145, 450), (189, 388), (181, 324)],
    "000630.jpg": [(261, 177), (493, 170), (501, 308), (482, 534), (472, 610),
                   (435, 661), (298, 678), (208, 649), (168, 600), (165, 539),
                   (187, 451), (225, 346)],
    "001620.jpg": [(48, 487), (77, 448), (139, 397), (177, 337), (239, 312),
                   (333, 284), (435, 291), (485, 312), (461, 426), (450, 514),
                   (414, 585), (351, 611), (132, 619), (71, 590)],
}
SIGMA_PX = 0.5
PAIR_ID_FACTOR = 2147483647


def load_map(path):
    cameras, points = {}, {}
    with (path / "images.txt").open() as source:
        for line in source:
            if line.startswith("#") or not line.strip():
                continue
            row = line.split()
            image_id = int(row[0])
            q = np.array(row[1:5], dtype=float)
            measurements = next(source).split()
            cameras[image_id] = {
                "name": row[9],
                "r": Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(),
                "t": np.array(row[5:8], dtype=float),
                "uv": np.array([
                    measurements[0::3], measurements[1::3],
                ], dtype=float).T - 0.5,
                "ids": np.array(measurements[2::3], int),
            }
    for line in (path / "points3D.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        row = line.split()
        points[int(row[0])] = (
            np.array(row[1:4], float),
            np.array(row[8:], int).reshape(-1, 2),
            np.array(row[4:7], dtype=np.uint8),
        )
    return cameras, points


def solve_pair(k, first, second):
    e, mask = cv2.findEssentialMat(first, second, k, method=cv2.RANSAC,
                                   prob=0.999, threshold=1.0, maxIters=5000)
    if e is None or e.shape != (3, 3):
        return None
    _, r, translation, mask = cv2.recoverPose(e, first, second, k, mask=mask)
    t = translation.ravel()
    keep = np.flatnonzero(mask.ravel())
    if len(keep) < 30:
        return None
    a = np.column_stack((np.eye(3), np.zeros(3)))
    b = np.column_stack((r, t))
    homogeneous = cv2.triangulatePoints(k @ a, k @ b, first[keep].T, second[keep].T)
    xyz = (homogeneous[:3] / homogeneous[3]).T
    centre = -r.T @ t
    rays = xyz - centre
    cosines = np.sum(xyz * rays, axis=1) / (
        np.linalg.norm(xyz, axis=1) * np.linalg.norm(rays, axis=1)
    )
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    on_car = np.array([
        cv2.pointPolygonTest(CAR, tuple(uv), False) >= 0 for uv in first[keep]
    ])
    if on_car.sum() < 30:
        return None
    median_angle = float(np.median(angles[on_car]))
    return r, t, keep, xyz, on_car, median_angle


def select_pair(database, k):
    cv2.setRNGSeed(566)
    candidates, results = [], []
    with sqlite3.connect(database) as connection:
        views = {
            name: (i, np.frombuffer(blob, dtype="<f4").reshape(-1, cols)[:, :2] - 0.5)
            for i, name, cols, blob in connection.execute(
                "SELECT image_id, name, cols, data FROM images JOIN keypoints USING(image_id) "
                "WHERE name BETWEEN ? AND ? ORDER BY name",
                (REFERENCE, f"{int(Path(REFERENCE).stem) + 150:06d}.jpg"),
            )
        }
        reference, reference_pixels = views.pop(REFERENCE)
        for name, (other, other_pixels) in views.items():
            first_id, second_id = sorted((reference, other))
            pair_key = first_id * PAIR_ID_FACTOR + second_id
            row = connection.execute("SELECT data FROM matches WHERE pair_id=?", (pair_key,)).fetchone()
            if row is None or not row[0]:
                continue
            pairs = np.frombuffer(row[0], dtype="<u4").reshape(-1, 2)
            if first_id != reference:
                pairs = pairs[:, ::-1]
            first = reference_pixels[pairs[:, 0]]
            second = other_pixels[pairs[:, 1]]
            result = solve_pair(k, first, second)
            if result is None:
                continue
            _, _, inliers, _, car, angle = result
            score = float(car.sum() * np.sin(np.radians(angle))**2)
            candidates.append(dict(frame=name, matches=len(pairs), inliers=len(inliers),
                                   car_inliers=int(car.sum()), parallax_deg=angle, score=score))
            if 3 <= angle <= 25:
                results.append((score, name, pairs, result))
    if not results:
        raise ValueError(f"No pair has enough object overlap and 3-25 degrees parallax: {candidates}")
    _, name, pairs, result = max(results, key=lambda row: row[0])
    return name, pairs, result, candidates


def projection(k, rotation, translation, point):
    camera = rotation @ point + translation
    x, y, z = camera
    fx, fy = k[0, 0], k[1, 1]
    pixel = np.array([fx * x / z + k[0, 2], fy * y / z + k[1, 2]])
    jacobian = np.array([[fx / z, 0, -fx * x / z**2],
                         [0, fy / z, -fy * y / z**2]]) @ rotation
    return pixel, jacobian


def residuals(k, observations, point):
    return np.concatenate([
        projection(k, r, t, point)[0] - uv for r, t, uv in observations
    ])


def jacobians(k, observations, point):
    return np.vstack([projection(k, r, t, point)[1] for r, t, _ in observations])


def rmse(k, observations, point):
    residual = residuals(k, observations, point).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def covariance(k, observations, point):
    # Adapted from recon/cameras/point_uncertainty.py. Reject unobservable axes
    # instead of reporting zero variance from a truncated pseudoinverse.
    j = jacobians(k, observations, point)
    _, singular, axes = np.linalg.svd(j, full_matrices=False)
    if singular[-1] <= singular[0] * 1e-9:
        raise ValueError("Point depth is unobservable")
    return (axes.T * (SIGMA_PX / singular)**2) @ axes


def write_evidence(run, timestamps, cameras, reference, other, selected):
    count = {}
    for item in selected:
        for image_id in item["observations"]:
            count[image_id] = count.get(image_id, 0) + 1
    extras = sorted(
        (i for i, n in count.items() if n >= 3 and i not in (reference, other)),
        key=lambda i: cameras[i]["name"],
    )
    first_in_time = extras[0] if extras else reference
    last_in_time = extras[-1] if extras else other
    ordered = list(dict.fromkeys((first_in_time, reference, other, last_in_time)))
    fig, panels = plt.subplots(1, len(ordered), figsize=(2.55 * len(ordered), 4.65),
                               squeeze=False, layout="constrained")
    palette = plt.get_cmap("tab20")
    for ax, image_id in zip(panels[0], ordered):
        camera = cameras[image_id]
        image = cv2.imread(str(run / "frames" / camera["name"]))
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        for item in selected:
            uv = item["observations"].get(image_id)
            if uv is None:
                continue
            label = item["label"]
            color = palette((label - 1) % 20)
            ax.scatter(*uv, s=33, color=color, edgecolor="white", linewidth=0.7)
            ax.annotate(label, uv, xytext=(5, 3), textcoords="offset points", fontsize=8,
                        color="white", bbox={"facecolor": "black", "alpha": 0.75, "pad": 1})
        prefix = {reference: "A  ", other: "B  "}.get(image_id, "")
        ax.set_title(f'{prefix}{timestamps[camera["name"]]:.2f} s')
        ax.set_axis_off()
    fig.savefig(run / "tracking.png", dpi=180)
    plt.close(fig)

    pair = np.array([item["pair_xyz"] for item in selected])
    multi = np.array([item["multi_xyz"] for item in selected])
    fig, panels = plt.subplots(1, 2, figsize=(8.2, 3.15), layout="constrained")
    for ax, axis, label in zip(panels, (0, 1), ("X / baseline", "Y / baseline")):
        for p, m in zip(pair, multi):
            ax.plot([p[axis], m[axis]], [p[2], m[2]], color="0.75", linewidth=0.7)
        ax.scatter(pair[:, axis], pair[:, 2], marker="x", c="#ac482a", label="Two images")
        ax.scatter(multi[:, axis], multi[:, 2], facecolors="none", edgecolors="#15577b",
                   label="Full sequence")
        ax.set(xlabel=label, ylabel="Z / baseline", aspect="equal")
        ax.grid(alpha=0.2)
    panels[0].legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(run / "comparison.png", dpi=180)
    plt.close(fig)


def write_trajectory(run, timestamps, cameras, poses, reference, other, selected):
    order = sorted(cameras, key=lambda i: cameras[i]["name"])
    times = [timestamps[cameras[i]["name"]] for i in order]
    centres = np.array([-poses[i][0].T @ poses[i][1] for i in order])
    origin = centres.mean(axis=0)
    _, _, axes = np.linalg.svd(centres - origin, full_matrices=False)
    planar = (centres - origin) @ axes[:2].T
    car = (np.array([item["multi_xyz"] for item in selected]) - origin) @ axes[:2].T
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    ax.plot(*planar.T, color="0.6", linewidth=0.8)
    scatter = ax.scatter(*planar.T, c=times, cmap="viridis", s=16)
    ax.scatter(*car.T, c="#ac482a", marker="+", label="Selected car points")
    for i, label in ((reference, "A"), (other, "B")):
        uv = planar[order.index(i)]
        ax.annotate(label, uv, xytext=(3, 7), textcoords="offset points", weight="bold")
    fig.colorbar(scatter, ax=ax, label="Time (s)")
    ax.set(xlabel="Trajectory PC 1 / baseline", ylabel="Trajectory PC 2 / baseline",
           aspect="equal")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(run / "trajectory.png", dpi=180)
    plt.close(fig)


def write_truck_cloud(run, points, k, poses, by_name, r0, t0, baseline):
    xyz = (np.stack([p[0] for p in points.values()]) @ r0.T + t0) / baseline
    rgb = np.stack([p[2] for p in points.values()])
    keep = np.ones(len(xyz), dtype=bool)
    for name, vertices in TRUCK_SILHOUETTES.items():
        r, t = poses[by_name[name]]
        camera_xyz = xyz @ r.T + t
        projected = camera_xyz @ k.T
        front = np.flatnonzero(keep & (camera_xyz[:, 2] > 0))
        uv = projected[front, :2] / projected[front, 2:]
        polygon = np.asarray(vertices, dtype=np.float32)
        keep[:] = False
        keep[front] = [cv2.pointPolygonTest(polygon, tuple(pixel), False) >= 0 for pixel in uv]
    xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) < 4:
        raise ValueError("Too few map points inside the truck silhouettes")

    with (run / "truck_cloud.ply").open("w") as cloud:
        cloud.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(cloud, np.column_stack((xyz, rgb)), fmt="%.8f %.8f %.8f %d %d %d")

    # Rotate only the display into the cloud's principal axes.
    centre = xyz.mean(axis=0)
    _, _, axes = np.linalg.svd(xyz - centre, full_matrices=False)
    if axes[2] @ -centre < 0:
        axes[2] *= -1
    rendered = (xyz - centre) @ axes.T
    fig, panels = plt.subplots(1, 2, figsize=(9.0, 2.95), layout="constrained")
    for ax, (elevation, azimuth, title) in zip(
        panels, ((39, -64, "Three-quarter view"), (12, 31, "Low oblique view"))
    ):
        el, az = np.radians([elevation, azimuth])
        view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([-np.sin(az), np.cos(az), 0])
        up = np.cross(view, right)
        depth_order = np.argsort(rendered @ view)
        image = rendered[depth_order] @ np.stack((right, up)).T
        ax.scatter(*image.T, c=rgb[depth_order] / 255, s=2.4, linewidths=0)
        ax.set_aspect("equal")
        ax.margins(0.04)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, pad=3)
    fig.savefig(run / "truck_reconstruction.png", dpi=220)
    plt.close(fig)
    return len(xyz)


def compare(run):
    k = np.array(json.loads((run / "calibration.json").read_text())["camera_matrix"])
    timestamps = json.loads((run / "timestamps.json").read_text())
    cameras, points = load_map(run / "model")
    name, pairs, result, candidates = select_pair(run / "database.db", k)
    by_name = {camera["name"]: i for i, camera in cameras.items()}
    if REFERENCE not in by_name or name not in by_name:
        raise ValueError("The independently selected pair is not fully registered in the multiview map")
    reference, other = by_name[REFERENCE], by_name[name]
    pair_r, pair_t, keep, xyz, on_car, _ = result
    first, second = cameras[reference], cameras[other]
    r0, t0 = first["r"], first["t"]
    global_r = second["r"] @ r0.T
    global_t = second["t"] - global_r @ t0
    baseline = np.linalg.norm(global_t)
    poses = {}
    for i, camera in cameras.items():
        relative_r = camera["r"] @ r0.T
        poses[i] = relative_r, (camera["t"] - relative_r @ t0) / baseline

    shared = []
    for idx, point in zip(keep[on_car], xyz[on_car]):
        ia, ib = pairs[idx]
        point_id = first["ids"][ia]
        if point_id < 0 or point_id != second["ids"][ib]:
            continue
        map_point, track, _ = points[point_id]
        initial = (r0 @ map_point + t0) / baseline
        # COLMAP can attach more than one SIFT detection from one image
        # to a point. Count each view once and retain the exact pair matches.
        pixels = {reference: first["uv"][ia], other: second["uv"][ib]}
        errors = {}
        for i, j in track:
            if i in (reference, other):
                continue
            uv = cameras[i]["uv"][j]
            predicted, _ = projection(k, *poses[i], initial)
            error = np.linalg.norm(uv - predicted)
            if i not in errors or error < errors[i]:
                pixels[int(i)] = uv
                errors[int(i)] = error
        if len(pixels) >= 4:
            shared.append((point_id, point, initial, pixels))
    shared.sort(key=lambda item: (-len(item[3]), item[0]))
    selected = []
    for point_id, pair_point, initial, pixels in shared:
        uv_a, uv_b = pixels[reference], pixels[other]
        if any(np.linalg.norm(uv_a - p["observations"][reference]) < 32 for p in selected):
            continue
        multi_observations = [(*poses[i], uv) for i, uv in pixels.items()]
        pair_observations = [(np.eye(3), np.zeros(3), uv_a), (pair_r, pair_t, uv_b)]
        held = [(*poses[i], uv) for i, uv in pixels.items() if i not in (reference, other)]
        fit = least_squares(lambda point: residuals(k, multi_observations, point), initial,
                            jac=lambda point: jacobians(k, multi_observations, point), method="lm")
        if not fit.success or any((r @ fit.x + t)[2] <= 0 for r, t, _ in multi_observations):
            continue
        selected.append({
            "label": len(selected) + 1, "point_id": int(point_id), "track_length": len(pixels),
            "pair_xyz": pair_point.tolist(), "multi_xyz": fit.x.tolist(),
            "distance": float(np.linalg.norm(pair_point - fit.x)),
            "pair_rmse_px": rmse(k, pair_observations, pair_point),
            "multi_rmse_px": rmse(k, multi_observations, fit.x),
            "held_view_pair_rmse_px": rmse(k, held, pair_point),
            "held_view_multi_rmse_px": rmse(k, held, fit.x),
            "pair_cov": covariance(k, pair_observations, pair_point).tolist(),
            "multi_cov": covariance(k, multi_observations, fit.x).tolist(),
            "observations": pixels,
        })
        if len(selected) == 12:
            break
    if len(selected) < 4:
        raise ValueError(f"Only {len(selected)} reproducible shared car points")
    write_evidence(run, timestamps, cameras, reference, other, selected)
    write_trajectory(run, timestamps, cameras, poses, reference, other, selected)
    truck_points = write_truck_cloud(run, points, k, poses, by_name, r0, t0, baseline)
    for item in selected:
        item["observations"] = {
            cameras[i]["name"]: uv.tolist() for i, uv in sorted(item["observations"].items())
        }
    angle = np.degrees(Rotation.from_matrix(pair_r @ global_r.T).magnitude())
    centre_cosine = (-pair_r.T @ pair_t) @ (-global_r.T @ global_t / baseline)
    summary = {
        "sampled_frames": len(timestamps), "registered_frames": len(cameras),
        "registered_times_s": sorted(timestamps[c["name"]] for c in cameras.values()),
        "map_points": len(points), "truck_cloud_points": truck_points, "reference": REFERENCE, "second": second["name"],
        "pair_times_s": [timestamps[REFERENCE], timestamps[second["name"]]],
        "candidates": candidates, "shared_car_tracks": len(shared),
        "relative_rotation_difference_deg": float(angle),
        "camera_centre_direction_difference_deg": float(np.degrees(np.arccos(np.clip(centre_cosine, -1, 1)))),
        "pair_second_pose": {"rotation": pair_r.tolist(), "translation": pair_t.tolist()},
        "full_baseline_map_units": float(baseline),
        "full_camera_poses": {
            camera["name"]: {"rotation": poses[i][0].tolist(), "translation": poses[i][1].tolist()}
            for i, camera in sorted(cameras.items(), key=lambda item: item[1]["name"])
        },
        "sigma_px": SIGMA_PX, "points": selected,
    }
    (run / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = ("label", "track_length", "pair_x", "pair_y", "pair_z", "multi_x", "multi_y",
               "multi_z", "distance", "pair_sigma_z", "multi_sigma_z")
    with (run / "points.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(columns)
        for item in selected:
            table.writerow((item["label"], item["track_length"], *item["pair_xyz"],
                            *item["multi_xyz"], item["distance"], np.sqrt(item["pair_cov"][2][2]),
                            np.sqrt(item["multi_cov"][2][2])))
    print(f'{len(cameras)}/{len(timestamps)} registered, {len(points)} map points, '
          f'{len(selected)} selected car tracks; pair {summary["pair_times_s"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    compare(parser.parse_args().run)
