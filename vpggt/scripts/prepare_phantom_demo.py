import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--confirm_row_order", action="store_true")
    args = parser.parse_args()

    if not args.confirm_row_order:
        parser.error(
            "Verify the exporter/CSV first, then pass --confirm_row_order: "
            "image 000000.png must match pose row 0, etc."
        )

    source = args.source.expanduser().resolve()
    output = args.out.expanduser().resolve()
    k_path = args.intrinsics.expanduser().resolve()

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not k_path.is_file():
        raise FileNotFoundError(
            f"Real calibrated intrinsics are required: {k_path}"
        )

    metadata = json.loads(
        (source / "dataset.json").read_text(encoding="utf-8")
    )
    if metadata.get("position_units") != "meters":
        raise ValueError("This converter expects metre-valued source poses")

    K = np.loadtxt(k_path, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("Intrinsics must be a finite 3x3 matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("fx and fy must be positive")
    if not np.allclose(K[2], [0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError("Invalid last row of K")

    with np.load(source / "poses.npz", allow_pickle=False) as data:
        poses = np.asarray(data["T_base_camera"], dtype=np.float64)
        inverse = np.asarray(data["T_camera_base"], dtype=np.float64)
        time_fields = {
            key: np.asarray(data[key])
            for key in (
                "bag_timestamp_ns",
                "image_header_timestamp_ns",
                "target_index",
            )
        }

    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Invalid pose shape: {poses.shape}")
    count = len(poses)
    if count == 0 or not np.isfinite(poses).all():
        raise ValueError("Empty or non-finite poses")
    if inverse.shape != poses.shape or not np.isfinite(inverse).all():
        raise ValueError("Invalid inverse-pose array")
    if any(value.shape != (count,) for value in time_fields.values()):
        raise ValueError("Timestamp/index lengths do not match poses")
    if metadata.get("samples") != count:
        raise ValueError("dataset.json sample count does not match poses")

    if not np.allclose(
        poses[:, 3, :], [0, 0, 0, 1], rtol=0, atol=1e-6
    ):
        raise ValueError("Invalid homogeneous pose rows")

    R = poses[:, :3, :3]
    if not np.allclose(
        R.transpose(0, 2, 1) @ R, np.eye(3), rtol=0, atol=1e-5
    ):
        raise ValueError("Pose rotations are not orthonormal")
    if not np.allclose(np.linalg.det(R), 1, rtol=0, atol=1e-5):
        raise ValueError("Pose rotations must have determinant +1")
    if not np.allclose(
        poses @ inverse, np.eye(4), rtol=0, atol=1e-5
    ):
        raise ValueError("T_base_camera / T_camera_base are inconsistent")

    images = sorted((source / "images").glob("*.png"))
    expected_names = [f"{i:06d}.png" for i in range(count)]
    if [path.name for path in images] != expected_names:
        raise ValueError(
            "Expected contiguous image names 000000.png ... "
            "and one image per pose row. Use an explicit CSV mapping otherwise."
        )

    for path in images:
        with Image.open(path) as image:
            if image.size != (640, 480) or image.mode != "RGB":
                raise ValueError(
                    f"Unexpected image format: {path}, "
                    f"size={image.size}, mode={image.mode}"
                )

    # All input validation above completes before creating the output.
    (output / "images").mkdir(parents=True)
    (output / "cameras").mkdir()
    records = []

    for i, image in enumerate(images):
        stem = image.stem
        shutil.copy2(image, output / "images" / image.name)
        np.savez_compressed(
            output / "cameras" / f"{stem}.npz",
            camera_pose=poses[i],
            camera_intrinsics=K,
        )
        records.append({
            "stem": stem,
            "source_pose_row": i,
            **{key: int(value[i]) for key, value in time_fields.items()},
        })

    manifest = {
        "source": str(source),
        "source_metadata": metadata,
        "pose_key": "T_base_camera",
        "pose_convention": "OpenCV c2w",
        "position_units": "meters",
        "intrinsics_file": str(k_path),
        "intrinsics": K.tolist(),
        "original_size_wh": [640, 480],
        "image_processing": "byte-for-byte copy; no resize or undistortion",
        "row_order_confirmed_by_user": True,
        "camera_role": "supplied observation; not declared independent GT",
        "frames": records,
    }
    (output / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {count} RGB/camera pairs: {output}")


if __name__ == "__main__":
    main()