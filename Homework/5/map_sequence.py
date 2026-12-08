"""Run the sparse COLMAP stages adapted from me566_project/recon/cameras."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--colmap", default="colmap")
    args = parser.parse_args()
    run = args.run
    calibration = json.loads((run / "calibration.json").read_text())
    k = calibration["camera_matrix"]
    # COLMAP places the centre of the upper-left pixel at (0.5, 0.5).
    params = ",".join(map(str, (k[0][0], k[1][1], k[0][2] + 0.5, k[1][2] + 0.5)))
    database = run / "database.db"
    sparse = run / "sparse"
    sparse.mkdir()

    def stage(name, *options):
        log_path = run / f"{name}.log"
        print(f"COLMAP {name}: {log_path}", flush=True)
        with log_path.open("w") as log:
            subprocess.run([args.colmap, name, *map(str, options)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)

    stage("feature_extractor", "--database_path", database, "--image_path", run / "frames",
          "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", 1,
          "--ImageReader.camera_params", params, "--SiftExtraction.use_gpu", 0,
          "--SiftExtraction.max_num_features", 4096, "--SiftExtraction.num_threads", 6)
    stage("sequential_matcher", "--database_path", database, "--SiftMatching.use_gpu", 0,
          "--SiftMatching.num_threads", 6, "--SequentialMatching.overlap", 10,
          "--SequentialMatching.quadratic_overlap", 0)
    stage("mapper", "--database_path", database, "--image_path", run / "frames",
          "--output_path", sparse, "--Mapper.num_threads", 6, "--Mapper.multiple_models", 0,
          "--Mapper.ba_refine_focal_length", 0, "--Mapper.ba_refine_principal_point", 0,
          "--Mapper.ba_refine_extra_params", 0)
    model = run / "model"
    model.mkdir()
    stage("model_converter", "--input_path", sparse / "0", "--output_path", model,
          "--output_type", "TXT")


if __name__ == "__main__":
    main()
