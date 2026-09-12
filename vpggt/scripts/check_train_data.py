#!/usr/bin/env python3
import argparse
import faulthandler
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/_abl_common.py")
    ap.add_argument("--items", action="store_true",
                    help="Also read a few real multi-view items per domain.")
    args = ap.parse_args()

    os.chdir(ROOT)
    print(f"[boot] pid={os.getpid()} root={ROOT}", flush=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(120, repeat=True)

    print("[import] numpy / torch / dataset classes", flush=True)
    import numpy as np
    import torch
    import cv2
    from vpggt.datasets import TarTanAirV1, Vkitti2, TumRGBD, C3VD
    from vpggt.datasets.utils.transforms import ColorJitter

    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    cfg = runpy.run_path(args.config)
    plan = json.loads(Path("outputs/checks/split_plan.json").read_text())

    specs = [
        ("tartanair_v1", TarTanAirV1, "TA", "TA_ANN", 1000, 69171, 70),
        ("vkitti2", Vkitti2, "VK", "VK_ANN", 655, 12509, 28),
        ("tum", TumRGBD, "TU", "TU_ANN", 10, 2042, 2),
        ("c3vd", C3VD, "C3", "C3_ANN", 0.15, 7998, 17),
    ]

    def check_item(value):
        batches = value if isinstance(value, list) else [value]
        total_images = 0

        for batch in batches:
            for key in ("images", "extrinsic", "intrinsic", "extrinsic_prior"):
                if key not in batch:
                    raise KeyError(f"Missing dataset output: {key}")
                array = batch[key]
                if torch.is_tensor(array):
                    array = array.detach().cpu().numpy()
                if not np.isfinite(np.asarray(array)).all():
                    raise ValueError(f"Non-finite dataset output: {key}")

            total_images += int(batch["images"].shape[0])

        if total_images != 24:
            raise ValueError(f"Expected 24 total images, got {total_images}")

    for name, cls, root_key, ann_key, zfar, expected_n, expected_s in specs:
        print(f"\n[load] {name}: {cfg[ann_key]}", flush=True)

        base = cls(
            dataset_location=cfg[root_key],
            annotation_dir=cfg[ann_key],
            z_far=zfar,
            use_cache=True,
            top_k=64,
            aug_crop=16,
            resolution=cfg["resolution"],
            transform=ColorJitter,
            seed=985,
            prior_clean_prob=0.0,
            prior_noisy_versions=(1, 2, 3, 4),
            require_noisy_priors=True,
        )

        if len(base) != expected_n:
            raise ValueError((name, "frame count", len(base), expected_n))

        ranges = [(int(s), int(e)) for s, e in base.seq_ranges]
        if len(ranges) != expected_s:
            raise ValueError((name, "sequence count", len(ranges), expected_s))

        for field in (
            base.all_rgb_paths, base.all_depth_paths,
            base.all_extrinsic, base.all_intrinsic,
        ):
            if len(field) != expected_n:
                raise ValueError(f"{name}: inconsistent cache-array lengths")

        allowed = {
            (Path(cfg[root_key]) / row["sequence"]).resolve()
            for row in plan[name]["train"]
        }
        observed = set()
        previous_end = 0

        print(f"[cache] checking {expected_s} sequence ranges and rankings",
              flush=True)

        for sequence_number, (s, e) in enumerate(ranges, 1):
            if s != previous_end or not s < e <= expected_n:
                raise ValueError(f"{name}: invalid sequence range {(s, e)}")
            previous_end = e

            directory = Path(base.all_rgb_paths[s]).parent
            physical = directory.resolve()
            if physical not in allowed or physical in observed:
                raise ValueError(f"{name}: unexpected/repeated sequence {physical}")
            observed.add(physical)

            for i in range(s, e):
                rgb = Path(base.all_rgb_paths[i])
                dep = Path(base.all_depth_paths[i])

                if rgb.parent != directory or dep.parent != directory:
                    raise ValueError(f"{name}: sequence range crosses directories")
                if str(rgb).rsplit("_rgb", 1)[0] != str(dep).rsplit("_depth", 1)[0]:
                    raise ValueError(f"{name}: RGB/depth frame mismatch at {i}")

                ranking = np.asarray(base.rank[i])
                if ranking.ndim != 1 or ranking.size == 0:
                    raise ValueError(f"{name}: empty/invalid ranking at {i}")
                if ranking.min() < s or ranking.max() >= e:
                    raise ValueError(f"{name}: ranking crosses sequences at {i}")

            # Check the cache-to-source camera association at both boundaries.
            for i in (s, e - 1):
                camera_file = (
                    str(base.all_rgb_paths[i]).rsplit("_rgb", 1)[0] + "_cam.npz"
                )
                with np.load(camera_file, allow_pickle=False) as camera:
                    np.testing.assert_allclose(
                        base.all_extrinsic[i], camera["camera_pose"],
                        rtol=1e-5, atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        base.all_intrinsic[i], camera["camera_intrinsics"],
                        rtol=1e-5, atol=1e-6,
                    )

            if sequence_number % 10 == 0 or sequence_number == expected_s:
                print(f"[cache] {name}: {sequence_number}/{expected_s}",
                      flush=True)

        if previous_end != expected_n or observed != allowed:
            raise ValueError(f"{name}: incomplete cache/split coverage")
        if set(base.noisy_extrinsics) != {1, 2, 3, 4}:
            raise ValueError(f"{name}: unexpected training noisy versions")

        target = int(cfg["train_samples"][name])
        resized = target @ base

        for epoch in (0, 1):
            resized.set_epoch(epoch)
            mapping = np.asarray(resized._idxs_mapping)
            if len(mapping) != target:
                raise ValueError(f"{name}: wrong resized length")
            if mapping.min() < 0 or mapping.max() >= len(base):
                raise ValueError(f"{name}: resized index out of bounds")
            print(
                f"[mapping] {name}: epoch={epoch}, logical={target}, "
                f"mapped_unique={len(np.unique(mapping))}",
                flush=True,
            )

        if args.items:
            s, e = min(ranges, key=lambda pair: pair[1] - pair[0])
            probes = [
                ("shortest-first", (s, 0, 24)),
                ("shortest-last", (e - 1, len(cfg["resolution"]) - 1, 24)),
            ]
            for label, key in probes:
                print(f"[item] {name}: {label} index={key}", flush=True)
                item = base[key]
                check_item(item)
                del item

            resized.set_epoch(0)
            sampler = resized.make_sampler(
                24, world_size=1, rank=0, drop_last=True
            )
            sampler.set_epoch(0)
            key = next(iter(sampler))
            print(f"[item] {name}: actual sampler tuple={key}", flush=True)
            item = resized[key]
            check_item(item)
            del item, sampler

        print(f"[PASS] {name}; real_item_probe={args.items}", flush=True)
        del resized, base

    faulthandler.cancel_dump_traceback_later()
    print("[PASS] training-data checks completed; no model was trained.")


if __name__ == "__main__":
    main()