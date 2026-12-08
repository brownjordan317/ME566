"""Run Homework 5's sparse SfM pipeline on prepared DTU images."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="DTU input directory")
    parser.add_argument("output", type=Path, help="Fresh SfM output directory")
    parser.add_argument("--colmap", default="colmap")
    args = parser.parse_args()
    meta = json.loads((args.scene / "sequence.json").read_text())
    intrinsics = json.loads((args.scene / "calibration.json").read_text())
    scale = np.array(meta["working_size"]) / np.array(intrinsics["image_size"])
    k = np.array(intrinsics["camera_matrix"])
    k[:2, :2] *= scale[:, None]
    k[:2, 2] = (k[:2, 2] + .5) * scale - .5
    args.output.mkdir(parents=True)
    for directory in ("frames", "masks"):
        (args.output / directory).symlink_to((args.scene / directory).resolve(), target_is_directory=True)
    (args.output / "calibration.json").write_text(json.dumps({
        "camera_matrix": k.tolist(), "image_size": meta["working_size"],
        "source": "Shared DTU intrinsics rescaled to prepared image size",
    }, indent=2) + "\n")
    subprocess.run([sys.executable, str(Path(__file__).with_name("map_sequence.py")),
                    str(args.output), "--colmap", args.colmap], check=True)


if __name__ == "__main__":
    main()
