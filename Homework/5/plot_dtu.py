"""Export DTU object tracks and render them beside a benchmark photograph."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from compare import load_map


def object_points(scene):
    cameras, points = load_map(scene / "model")
    masks = {}
    for image_id, camera in cameras.items():
        mask = plt.imread(scene / "masks" / camera["name"])
        masks[image_id] = (mask[..., 0] if mask.ndim == 3 else mask) > .5
    retained = []
    for xyz, track, rgb in points.values():
        votes = {}
        for image_id, keypoint in track:
            x, y = np.rint(cameras[image_id]["uv"][keypoint]).astype(int)
            mask = masks[image_id]
            inside = 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]
            votes[image_id] = votes.get(image_id, False) or inside
        inside_count = sum(votes.values())
        if inside_count >= 3 and 2 * inside_count > len(votes):
            retained.append([*xyz, *rgb])
    if not retained:
        raise ValueError(f"No mask-supported points in {scene.name}")
    cloud = np.array(retained)
    with (scene / "landmarks.ply").open("w") as output:
        output.write(f"ply\nformat ascii 1.0\nelement vertex {len(cloud)}\n"
                     "property float x\nproperty float y\nproperty float z\n"
                     "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(output, cloud, fmt="%.8f %.8f %.8f %d %d %d")
    return cloud, len(cameras), len(points)


def plot_scene(axes, scene, view):
    points, registered, total = object_points(scene)
    model = scene / "model"
    rows = (model / "images.txt").read_text().splitlines()
    poses = [row.split() for row in rows if not row.startswith("#")][::2]
    pose = min(poses, key=lambda row: abs(int(Path(row[-1]).stem) - view))
    photo = pose[-1]
    quaternion = np.array(pose[1:5], float)
    rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    translation = np.array(pose[5:8], float)
    cameras = (model / "cameras.txt").read_text().splitlines()
    camera = next(row.split() for row in cameras if row.split()[:1] == [pose[8]])
    _, camera_type, width, height, *params = camera
    if camera_type != "PINHOLE":
        raise ValueError(f"Expected PINHOLE camera for {scene.name}")
    fx, fy, cx, cy = map(float, params)
    xyz = points[:, :3] @ rotation.T + translation
    positive = xyz[:, 2] > 0
    xyz = xyz[positive]
    uv = xyz[:, :2] / xyz[:, 2:] * [fx, fy] + [cx - 0.5, cy - 0.5]
    order = np.argsort(-xyz[:, 2])
    image = plt.imread(scene / "frames" / photo)
    mask = plt.imread(scene / "masks" / photo)
    y, x = np.nonzero(mask[..., 0] > .5 if mask.ndim == 3 else mask > .5)
    axes[0].imshow(image)
    axes[1].scatter(*uv[order].T, c=points[positive][order, 3:6] / 255,
                    linewidths=0, s=1.5)
    for ax, title in zip(axes, (f"{scene.name} photograph", f"{len(points):,} SfM landmarks")):
        ax.set(xlim=(max(0, x.min()-14), min(int(width), x.max()+14)),
               ylim=(min(int(height), y.max()+14), max(0, y.min()-14)),
               aspect="equal", title=title)
        ax.set_axis_off()
    return registered, total, len(points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), layout="constrained")
    results = [plot_scene(axes[:2], args.scenes / "scan24", 24),
               plot_scene(axes[2:], args.scenes / "scan63", 24)]
    summary = args.output.with_name("dtu_counts.tex")
    macros = []
    for suffix, counts in zip(("Building", "Fruit"), results):
        print(suffix, counts)
        for label, value in zip(("Registered", "Map", "Object"), counts):
            macros.append(f"\\newcommand{{\\Dtu{suffix}{label}}}{{{value:,}}}")
    summary.write_text("\n".join(macros) + "\n")
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
