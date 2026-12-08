"""Turn an executed Homework 5 run into LaTeX tables and summary values."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    data = json.loads((run / "results.json").read_text())
    calibration = json.loads((run / "calibration.json").read_text())
    points = data["points"]
    pair = next(item for item in data["candidates"] if item["frame"] == data["second"])
    pair_sigma = np.sqrt([p["pair_cov"][2][2] for p in points])
    multi_sigma = np.sqrt([p["multi_cov"][2][2] for p in points])

    def median(key):
        return f"{np.median([p[key] for p in points]):.3f}"

    scalars = {
        "NumCal": len(calibration["checkerboard_frames"]),
        "CalRms": f'{calibration["rms_px"]:.3f}',
        "FocalX": f'{calibration["camera_matrix"][0][0]:.2f}',
        "FocalY": f'{calibration["camera_matrix"][1][1]:.2f}',
        "CentreX": f'{calibration["camera_matrix"][0][2]:.2f}',
        "CentreY": f'{calibration["camera_matrix"][1][2]:.2f}',
        "Distortion": ", ".join(f"{d:.5f}" for d in calibration["distortion"]),
        "NumSampled": data["sampled_frames"],
        "NumRegistered": data["registered_frames"],
        "NumTruckPoints": f'{data["truck_cloud_points"]:,}',
        "NumMapPoints": f'{data["map_points"]:,}',
        "FirstRegistered": f'{data["registered_times_s"][0]:.2f}',
        "LastRegistered": f'{data["registered_times_s"][-1]:.2f}',
        "TimeA": f'{data["pair_times_s"][0]:.2f}',
        "TimeB": f'{data["pair_times_s"][1]:.2f}',
        "FrameA": Path(data["reference"]).stem,
        "FrameB": Path(data["second"]).stem,
        "PairParallax": f'{pair["parallax_deg"]:.2f}',
        "PairMatches": pair["matches"],
        "PairInliers": pair["inliers"],
        "PairCarInliers": pair["car_inliers"],
        "NumSelected": len(points),
        "NumShared": data["shared_car_tracks"],
        "MinTrack": min(p["track_length"] for p in points),
        "MaxTrack": max(p["track_length"] for p in points),
        "MedianTrack": f'{np.median([p["track_length"] for p in points]):g}',
        "MedianDistance": median("distance"),
        "NumDeeper": sum(p["pair_xyz"][2] > p["multi_xyz"][2] for p in points),
        "PairFitError": median("pair_rmse_px"),
        "MultiFitError": median("multi_rmse_px"),
        "PairHeldError": median("held_view_pair_rmse_px"),
        "MultiHeldError": median("held_view_multi_rmse_px"),
        "RotationDifference": f'{data["relative_rotation_difference_deg"]:.2f}',
        "DirectionDifference": f'{data["camera_centre_direction_difference_deg"]:.2f}',
        "SigmaPx": data["sigma_px"],
        "PairDepthSigma": f"{np.median(pair_sigma):.4f}",
        "MultiDepthSigma": f"{np.median(multi_sigma):.4f}",
        "DepthSigmaRatio": f"{np.median(pair_sigma / multi_sigma):.1f}",
    }
    (run / "report_values.tex").write_text(
        "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in scalars.items())
    )

    def write_rows(name, rows):
        (run / name).write_text("".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows))

    write_rows("coordinates.tex", (
        (p["label"], p["track_length"], *(f"{x:.3f}" for x in p["pair_xyz"]),
         *(f"{x:.3f}" for x in p["multi_xyz"]), f'{p["distance"]:.3f}',
         f"{a:.4f}", f"{b:.4f}")
        for p, a, b in zip(points, pair_sigma, multi_sigma)
    ))
    write_rows("pair_candidates.tex", (
        (Path(p["frame"]).stem, p["matches"], p["inliers"], p["car_inliers"],
         f'{p["parallax_deg"]:.2f}', f'{p["score"]:.1f}',
         "Selected" if p["frame"] == data["second"] else "")
        for p in data["candidates"]
    ))


if __name__ == "__main__":
    main()
