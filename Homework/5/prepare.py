"""Calibrate from checkerboard video and prepare the full car orbit for SfM."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def sample(path, interval):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"Invalid frame rate for {path}")
    stride = max(1, round(interval * fps))
    try:
        index = 0
        while capture.grab():
            if index % stride == 0:
                ok, image = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index} of {path}")
                image = cv2.resize(image, (540, 960), interpolation=cv2.INTER_AREA)
                yield index, index / fps, image
            index += 1
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    args.output.mkdir(parents=True)
    board = np.zeros((54, 3), dtype=np.float32)
    board[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
    observations, accepted = [], []
    for frame, _, image in sample(args.videos / "cal.mp4", 1.0):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCornersSB(gray, (9, 6), cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            observations.append(corners)
            accepted.append(frame)
            if len(observations) == 1:
                cv2.drawChessboardCorners(image, (9, 6), corners, ok)
                cv2.imwrite(str(args.output / "calibration_view.jpg"), image)
    if len(observations) < 10:
        raise ValueError(f"Only {len(observations)} usable checkerboard frames")
    size = (540, 960)
    rms, k, distortion, _, _ = cv2.calibrateCamera(
        [board] * len(observations), observations, size, None, None
    )
    calibration = {
        "camera_matrix": k.tolist(), "distortion": distortion.ravel().tolist(),
        "image_size": size, "rms_px": rms, "checkerboard_frames": accepted,
    }
    (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    frames = args.output / "frames"
    frames.mkdir()
    timestamps = {}
    for frame, time, image in sample(args.videos / "car_scan.mp4", 0.5):
        name = f"{frame:06d}.jpg"
        rectified = cv2.undistort(image, k, distortion)
        if not cv2.imwrite(str(frames / name), rectified, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Failed to write {name}")
        timestamps[name] = time
    (args.output / "timestamps.json").write_text(json.dumps(timestamps, indent=2) + "\n")
    print(f"{len(accepted)} calibration views, {rms:.3f} px RMS, {len(timestamps)} orbit frames")


if __name__ == "__main__":
    main()
