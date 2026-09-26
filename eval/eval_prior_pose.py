#!/usr/bin/env python3
"""VPGGT benchmark evaluator — protocol v3.5: prior-conditioned pose / depth. (Metric scale = Stage 2, not here.)

rows     final @ each coverage ratio (+ AA/AU/UU pair buckets at partial coverage); 'copy' = copy-on-anchors baseline
         at partial coverage (sim(3)-stitch the vision-only estimate onto the prior over anchored frames, then take the
         prior on those frames: does the model beat stitching?); 'prior' = the input itself; IT0..IT{K-1} (--dump_iters).
metrics  RRA/RTA@{2,5,15}, AUC@{15,30} (the existing integer-bin histogram/CDF implementation in summarize()),
         ATE (sim(3), GT units), depth AbsRel / delta<1.25 (median-aligned).
         GT pairs with baseline < EPS_T have no translation direction: excluded from RTA/AUC (n_pairs_T), kept in RRA
         (n_pairs_R). A zero predicted baseline against a moving GT scores 90 deg.
window   Up to --windows_per_scene non-overlapping strided windows per scene, selected by window_starts().
         The existing canonical scene identity and noise seeds are unchanged.
records  <out>/<arch>__<data>__f{F}s{S}__<eval_id>.jsonl (aggregate rows)
         + .windows.jsonl (per-window raw errors and summaries)
         + .groups.json / .groups.csv (grouped metrics)
         + .coverage.json (coverage and failure records).
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, subprocess, sys, time, zlib
import cv2, numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation
import inspect
import random
import csv
import re
from pathlib import Path
from decimal import Decimal, InvalidOperation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vpggt.models.vpggt import VPGGT
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri
from vpggt.utils.geometry import closed_form_inverse_se3
from vpggt.datasets.utils.sensor_noise import SENSOR_PROFILES, corrupt_trajectory, scale_noise_profile
from vpggt.datasets.utils.imu_dr import IMU_SPECS, load_axis_map, window_dead_reckoning
from vpggt.heads.head_act import activate_pose

PROTOCOL = "v3.5"
BASE = "checkpoints/OmniVGGT.safetensors"
EPS_T = 1e-6
MKEYS = [
    "RRA2", "RRA5", "RRA15",
    "RTA2", "RTA5", "RTA15",
    "AUC15", "AUC30",
    "RTA2_dir", "RTA5_dir", "RTA15_dir",
    "AUC15_dir", "AUC30_dir",
    "n_pairs_R", "n_pairs_T",
    "ATE", "AbsRel", "d125",
    "AbsRel_unprovided", "d125_unprovided",
    "n_depth_frames", "n_depth_unprovided",
    "n_windows", "n_scenes",
]


#  provenance
def git_rev():
    try: return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception: return "nogit"

def sha8(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
        return h.hexdigest()[:8]
    except Exception: return "nofile"

def find_run_meta(ckpt):
    d = os.path.dirname(os.path.abspath(ckpt))
    for _ in range(3):
        f = os.path.join(d, "vpggt_meta.json")
        if os.path.exists(f):
            try: return json.load(open(f))
            except Exception: return {}
        d = os.path.dirname(d)
    return {}


#  data
def discover_scenes(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if any(f.endswith("_cam.npz") for f in filenames):
            out.append(dirpath); dirnames[:] = []
    return sorted(out)

def load_scene(scene_dir):
    frames, c2w, intrinsics, ids = [], [], [], []
    camera_files = glob.glob(os.path.join(scene_dir, "*_cam.npz"))

    def order_key(path):
        name = os.path.basename(path)[:-len("_cam.npz")]
        try:
            number = Decimal(name)
            if number.is_finite():
                return (0, number)
        except InvalidOperation:
            pass
        return (1, name)

    for camera_file in sorted(camera_files, key=order_key):
        stem = camera_file[:-len("_cam.npz")]

        rgb = next(
            (p for p in (stem + "_rgb.png", stem + "_rgb.jpg")
             if os.path.isfile(p)),
            None,
        )
        dep = next(
            (p for p in (stem + "_depth.npy", stem + "_depth.png")
             if os.path.isfile(p)),
            None,
        )

        # All current benchmark domains require RGB and depth supervision.
        if rgb is None or dep is None:
            raise FileNotFoundError(
                f"Incomplete benchmark frame: {stem}; RGB={rgb}, depth={dep}"
            )

        with np.load(camera_file, allow_pickle=False) as z:
            T = np.asarray(z["camera_pose"], dtype=np.float64)
            K = np.asarray(z["camera_intrinsics"], dtype=np.float64)

        if T.shape != (4, 4) or K.shape != (3, 3):
            raise ValueError(f"Bad camera shapes: {camera_file}")
        if not np.isfinite(T).all() or not np.isfinite(K).all():
            raise ValueError(f"Non-finite camera arrays: {camera_file}")
        if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"Bad homogeneous camera matrix: {camera_file}")

        R = T[:3, :3]
        if (not np.allclose(R.T @ R, np.eye(3), atol=2e-3)
                or not np.isclose(np.linalg.det(R), 1.0, atol=2e-3)):
            raise ValueError(f"Invalid GT rotation: {camera_file}")
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"Invalid GT focal length: {camera_file}")

        frames.append((rgb, dep))
        c2w.append(T)
        intrinsics.append(K)

        try:
            ids.append(int(os.path.basename(stem)))
        except ValueError:
            ids.append(-1)

    if not frames:
        raise ValueError(f"No complete frames in {scene_dir}")

    return (
        frames,
        np.stack(c2w),
        np.stack(intrinsics),
        np.asarray(ids),
    )

def read_depth(path, png_divisor=None):
    if path.endswith(".npy"):
        depth = np.load(path, allow_pickle=False).astype(np.float32)
    else:
        if png_divisor is None or png_divisor <= 0:
            raise ValueError(
                f"Declare --png_depth_divisor for PNG depth: {path}"
            )
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Unreadable depth: {path}")
        depth = raw.astype(np.float32) / png_divisor

    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Unexpected depth shape: {path}: {depth.shape}")
    return depth

def prep_images(paths, target=518):
    ims, scales = [], []
    for p in paths:
        im = Image.open(p).convert("RGB"); W, H = im.size
        nw, nh = target, max(14, int(round(H * target / W / 14) * 14))
        ims.append(torch.from_numpy(np.asarray(im.resize((nw, nh), Image.BICUBIC), dtype=np.float32) / 255.0).permute(2, 0, 1))
        scales.append((nw / W, nh / H))
    return torch.stack(ims), scales

def scene_identity(scene):
    # Stable across repository relocations and split symlinks.
    root = Path("datasets/processed").resolve()
    physical = Path(scene).resolve()
    return physical.relative_to(root).as_posix()

def scene_key(scene):
    return zlib.crc32(scene_identity(scene).encode())

def window_starts(n, frames, stride, max_windows):
    span = (frames - 1) * stride + 1
    if n < span:
        return []

    # Up to max_windows, spread over the sequence.
    # Raw temporal spans do not overlap.
    count = min(max_windows, n // span)
    if count == 1:
        return [(n - span) // 2]

    starts = np.rint(np.linspace(0, n - span, count)).astype(int)
    if len(set(starts.tolist())) != count:
        raise RuntimeError("Duplicate window starts")
    if np.any(np.diff(starts) < span):
        raise RuntimeError("Unexpected overlapping temporal spans")
    return starts.tolist()

def iter_scene_windows(scenes, args, audit):
    for si, scene in enumerate(scenes):
        entry = audit["scenes"][si]
        sid = entry["scene_id"]

        entry["status"] = "loading"
        audit["active"] = {
            "stage": "load_scene",
            "scene_id": sid,
        }

        frames, c2w, K, ids = load_scene(scene)
        starts = window_starts(
            len(frames),
            args.frames,
            args.stride,
            args.windows_per_scene,
        )

        entry.update({
            "n_frames": len(frames),
            "required_span": (args.frames - 1) * args.stride + 1,
            "starts": [int(start) for start in starts],
            "n_completed": 0,
        })

        if not starts:
            entry["status"] = "skipped_gt"
            entry["reason"] = "too_short"
            print(f"[skip_gt] too short: {scene}, frames={len(frames)}")
            continue

        entry["status"] = "running"

        for wi, start in enumerate(starts):
            audit["active"] = {
                "stage": "window",
                "scene_id": sid,
                "window_index": wi,
                "start": int(start),
            }

            yield si, wi, scene, frames, c2w, K, ids, start

            # Increment only after the existing loop body has completed.
            entry["n_completed"] += 1

        entry["status"] = "ok"

    audit["active"] = None


# metrics
def pairwise_errors(c2w_gt, c2w_est):
    """rot [P] deg; tra [P] deg (NaN when the GT pair has no baseline); pairs [P,2] (i<j)."""
    # [FIX] Non-finite predictions are failures, not unscorable GT pairs.
    if not np.isfinite(c2w_gt).all() or not np.isfinite(c2w_est).all():
        raise ValueError("Non-finite poses passed to pairwise_errors")

    rot, tra, pairs = [], [], []
    S = len(c2w_gt)
    for i in range(S):
        for j in range(i + 1, S):
            Ra = c2w_gt[i][:3, :3].T @ c2w_gt[j][:3, :3]; Rb = c2w_est[i][:3, :3].T @ c2w_est[j][:3, :3]
            rot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))
            ta = c2w_gt[i][:3, :3].T @ (c2w_gt[j][:3, 3] - c2w_gt[i][:3, 3])
            tb = c2w_est[i][:3, :3].T @ (c2w_est[j][:3, 3] - c2w_est[i][:3, 3])
            na, nb = np.linalg.norm(ta), np.linalg.norm(tb)
            # [FIX] GT uses a metric validity threshold; prediction has an arbitrary gauge.
            if na < EPS_T:
                tra.append(float("nan"))
            elif nb == 0.0:
                tra.append(90.0)
            else:
                tra.append(
                    np.degrees(
                        np.arccos(
                            np.clip(np.dot(ta / na, tb / nb), -1.0, 1.0)
                        )
                    )
                )
            pairs.append((i, j))
    return np.asarray(rot), np.asarray(tra), np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

def pair_masks(pairs, anchored, S):
    a = np.zeros(S, dtype=bool); a[[i for i in anchored if i < S]] = True
    if pairs.size == 0:
        z = np.zeros(0, dtype=bool); return {"AA": z, "AU": z, "UU": z}
    pi, pj = a[pairs[:, 0]], a[pairs[:, 1]]
    return {"AA": pi & pj, "AU": pi ^ pj, "UU": ~(pi | pj)}

def summarize(rot, tra):
    out = {k: float("nan") for k in MKEYS}
    out.update(n_pairs_R=int(rot.size), n_pairs_T=0)

    if rot.size == 0:
        return out

    if not np.isfinite(rot).all():
        raise ValueError("Non-finite rotation errors")

    # NaN translation is reserved for a GT pair with no valid baseline.
    valid_t = np.isfinite(tra)
    out["n_pairs_T"] = int(valid_t.sum())

    for threshold in (2, 5, 15):
        out[f"RRA{threshold}"] = 100.0 * np.mean(rot < threshold)

    if not valid_t.any():
        return out

    directed = tra[valid_t]
    sign_free = np.minimum(directed, 180.0 - directed)

    def auc(t_errors, threshold):
        errors = np.maximum(rot[valid_t], t_errors)
        histogram, _ = np.histogram(
            errors, bins=np.arange(threshold + 1)
        )
        return float(
            100.0 * np.cumsum(histogram / len(errors)).mean()
        )

    for suffix, errors in (("", sign_free), ("_dir", directed)):
        for threshold in (2, 5, 15):
            out[f"RTA{threshold}{suffix}"] = float(
                100.0 * np.mean(errors < threshold)
            )
        for threshold in (15, 30):
            out[f"AUC{threshold}{suffix}"] = auc(errors, threshold)

    return out

def kabsch(P, Q, with_scale=True):
    """min ||s R P + t - Q||. Returns (s, R, t); s=1 when P has no spread."""
    P, Q = np.asarray(P, float), np.asarray(Q, float); n = len(P)
    muP, muQ = P.mean(0), Q.mean(0); X, Y = P - muP, Q - muQ
    U, D, Vt = np.linalg.svd(Y.T @ X / n); Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: Sg[2, 2] = -1.0
    R = U @ Sg @ Vt; varP = float((X ** 2).sum()) / n
    s = float((D * np.diag(Sg)).sum() / varP) if (with_scale and varP > 1e-16) else 1.0
    return s, R, muQ - s * R @ muP

def sim3_apply(c2w, s, R, t):
    out = c2w.copy(); out[:, :3, :3] = R @ c2w[:, :3, :3]; out[:, :3, 3] = s * (R @ c2w[:, :3, 3].T).T + t
    return out

def ate_rmse(pred_c2w, gt_c2w, with_scale=True):
    if len(pred_c2w) < 3: return float("nan")
    P, Q = pred_c2w[:, :3, 3], gt_c2w[:, :3, 3]; s, R, t = kabsch(P, Q, with_scale)
    return float(np.sqrt((((s * (R @ P.T).T + t) - Q) ** 2).sum(1).mean()))

def copy_on_anchors(c2w_vis, c2w_prior, anchored):
    A = [int(i) for i in anchored]
    if len(A) < 3:
        return None

    P = c2w_vis[A, :3, 3]
    Q = c2w_prior[A, :3, 3]

    # A position-only Sim3 stitch is not uniquely constrained
    # by a collapsed or collinear anchor configuration.
    for X in (P - P.mean(0), Q - Q.mean(0)):
        singular_values = np.linalg.svd(X, compute_uv=False)
        if singular_values[0] <= 0:
            return None
        if singular_values[1] <= 1e-8 * singular_values[0]:
            return None

    scale, rotation, translation = kabsch(P, Q, True)
    if not np.isfinite(scale) or scale <= 0:
        return None

    out = sim3_apply(c2w_vis, scale, rotation, translation)
    out[A] = c2w_prior[A]
    return out

def depth_metrics(pred, gt, z_far=0.0):
    # Eligibility depends ONLY on GT, not on whether the prediction succeeds.
    mask = np.isfinite(gt) & (gt > 1e-4)
    if z_far > 0:
        mask &= gt < z_far

    if mask.sum() < 100:
        return None

    p = np.asarray(pred[mask], dtype=np.float64)
    g = np.asarray(gt[mask], dtype=np.float64)

    if not np.isfinite(p).all() or np.any(p <= 0):
        raise FloatingPointError(
            "Invalid predicted depth on GT-valid pixels; "
            "the run is not allowed to discard those pixels."
        )

    median_p = np.median(p)
    if not np.isfinite(median_p) or median_p <= 0:
        raise FloatingPointError("Invalid depth alignment scale")

    p = p * (np.median(g) / median_p)
    if not np.isfinite(p).all():
        raise FloatingPointError("Non-finite aligned depth")

    abs_rel = np.mean(np.abs(p - g) / g)
    delta = 100.0 * np.mean(np.maximum(p / g, g / p) < 1.25)
    return float(abs_rel), float(delta)


#  aggregation
def new_bucket():
    return {
        "rot": [], "tra": [], "pairs": [], "cam": [],
        "ate": [], "ar": [], "dl": [],
        "ar_u": [], "dl_u": [],
        "window_ids": [], "scene_ids": [],
    }

def agg(bucket, S, mask_name=None):
    rr, tt = [], []

    for rot, tra, pairs, cam in zip(
        bucket["rot"], bucket["tra"],
        bucket["pairs"], bucket["cam"]
    ):
        if mask_name is not None:
            selected = pair_masks(pairs, cam.tolist(), S)[mask_name]
            rot, tra = rot[selected], tra[selected]
        rr.append(rot)
        tt.append(tra)

    rot = np.concatenate(rr) if rr else np.empty(0)
    tra = np.concatenate(tt) if tt else np.empty(0)
    result = summarize(rot, tra)

    result["n_windows"] = len(bucket["window_ids"])
    result["n_scenes"] = len(set(bucket["scene_ids"]))
    result["support_sha256"] = hashlib.sha256(
        json.dumps(sorted(bucket["window_ids"])).encode()
    ).hexdigest()

    result["n_depth_frames"] = 0
    result["n_depth_unprovided"] = 0

    if mask_name is None:
        for key, source in (
            ("ATE", "ate"),
            ("AbsRel", "ar"),
            ("d125", "dl"),
            ("AbsRel_unprovided", "ar_u"),
            ("d125_unprovided", "dl_u"),
        ):
            values = np.asarray(bucket[source], dtype=float)
            valid = values[np.isfinite(values)]
            result[key] = float(valid.mean()) if valid.size else float("nan")

        result["n_depth_frames"] = len(bucket["ar"])
        result["n_depth_unprovided"] = len(bucket["ar_u"])

    return result

def _jsonable(arr):
    # [FIX] Preserve precision; round only for display.
    return [
        None if not np.isfinite(x) else float(x)
        for x in arr
    ]


#  grouped reporting and coverage
GROUP_SCHEMA = "scene-groups-r1"


def load_scene_group_map(path):
    """Optional mapping: canonical scene-path prefix -> environment metadata."""
    if not path:
        return {}

    with open(path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, dict):
        raise TypeError("Scene group map must be a JSON object.")

    for prefix, spec in mapping.items():
        if (
            not isinstance(prefix, str)
            or "\\" in prefix
            or any(part in {"", ".", ".."} for part in prefix.split("/"))
        ):
            raise ValueError(f"Invalid canonical scene prefix: {prefix!r}")

        if not isinstance(spec, dict):
            raise TypeError(f"Invalid group entry for {prefix}")

        environment_id = spec.get("environment_id")
        if not isinstance(environment_id, str) or not environment_id.strip():
            raise ValueError(f"{prefix}: environment_id must be non-empty")

        for key in ("environment", "difficulty"):
            value = spec.get(key)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{prefix}: {key} must be a string or null")

    return mapping


def scene_group(scene_id, mapping):
    """
    Group using the canonical scene_id, not the split-root-relative path.
    Explicit prefix mappings take priority.
    """
    for prefix in sorted(mapping, key=len, reverse=True):
        if scene_id == prefix or scene_id.startswith(prefix + "/"):
            spec = mapping[prefix]
            environment_id = spec["environment_id"]
            return {
                "environment_id": environment_id,
                "environment": (
                    spec.get("environment")
                    or environment_id.rsplit("/", 1)[-1]
                ),
                "difficulty": spec.get("difficulty"),
                "source": f"map:{prefix}",
            }

    # Recognize only this explicit directory convention:
    # .../<environment>/Data_easy|Data_hard/P<number>/...
    parts = scene_id.split("/")
    candidates = [
        i
        for i in range(1, len(parts) - 1)
        if parts[i] in {"Data_easy", "Data_hard"}
        and re.fullmatch(r"P[0-9]+", parts[i + 1])
    ]

    if len(candidates) == 1:
        i = candidates[0]
        return {
            "environment_id": "/".join(parts[:i]),
            "environment": parts[i - 1],
            "difficulty": parts[i][len("Data_"):],
            "source": "path:environment/Data_difficulty/Pnumber",
        }

    # Do not invent an environment from P000 or from a dataset alias.
    return {
        "environment_id": None,
        "environment": None,
        "difficulty": None,
        "source": "unmapped",
    }


def finite_json(value):
    """Use null for undefined numerical values in the new sidecar files."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_coverage(audit):
    path = audit.get("_path")
    if not path:
        return

    scenes = audit.get("scenes", [])
    payload = {
        key: value
        for key, value in audit.items()
        if not key.startswith("_")
    }
    payload["counts"] = {
        "scenes_selected": len(scenes),
        "scenes_ok": sum(s["status"] == "ok" for s in scenes),
        "scenes_skipped_gt": sum(
            s["status"] == "skipped_gt" for s in scenes
        ),
        "scenes_failed": sum(s["status"] == "failed" for s in scenes),
        "windows_planned": sum(len(s.get("starts", [])) for s in scenes),
        "windows_completed": sum(s.get("n_completed", 0) for s in scenes),
    }

    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(
            finite_json(payload),
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    os.replace(temporary, path)


def bucket_from_windows(windows, row_key):
    """Rebuild the existing bucket representation without rerunning inference."""
    bucket = new_bucket()

    for window in windows:
        row = window["rows"].get(row_key)
        if row is None:
            continue

        for key in ("rot", "tra"):
            bucket[key].append(np.asarray([
                np.nan if value is None else value
                for value in row[key]
            ], dtype=np.float64))

        bucket["pairs"].append(
            np.asarray(row["pairs"], dtype=np.int64).reshape(-1, 2)
        )
        bucket["cam"].append(
            np.asarray(row["cam_idx"], dtype=np.int64)
        )
        bucket["ate"].append(
            np.nan if row["ATE"] is None else row["ATE"]
        )
        bucket["window_ids"].append(window["window_id"])
        bucket["scene_ids"].append(window["scene_id"])

        for depth_row in row.get("depth_frames", []):
            if depth_row is None:
                continue

            ar = depth_row["AbsRel"]
            delta = depth_row["d125"]
            bucket["ar"].append(ar)
            bucket["dl"].append(delta)

            if not depth_row["supplied"]:
                bucket["ar_u"].append(ar)
                bucket["dl_u"].append(delta)

    return bucket


def build_group_report(windows, records, S):
    """
    Reuse the original agg() for all pooled groups.
    The original records are not modified.
    """
    if not windows or not records:
        raise ValueError("Cannot group an empty evaluation.")

    eval_ids = {
        item["eval_id"]
        for item in list(windows) + list(records)
    }
    if len(eval_ids) != 1:
        raise ValueError("Mixed eval_id values in grouped reporting.")

    window_ids = [window["window_id"] for window in windows]
    if len(window_ids) != len(set(window_ids)):
        raise ValueError("Duplicate window_id values in one evaluation.")

    # Specifications come from the actual original aggregate rows.
    # Examples: final, final:AA, copy:UU, prior, anchor, IT0.
    specifications = []
    label_ratios = {}

    for record in records:
        base_row, separator, mask_name = record["row"].partition(":")
        if separator and mask_name not in {"AA", "AU", "UU"}:
            raise ValueError(f"Unsupported pair bucket: {record['row']}")

        ratio = record["prior"]["ratio"]
        row_key = f"{base_row}@{ratio:.2f}"

        previous = label_ratios.setdefault(row_key, ratio)
        if previous != ratio:
            raise ValueError(
                "Two ratios collide in the existing two-decimal row key."
            )

        specifications.append(
            (row_key, mask_name if separator else None)
        )

    def calculate(selected_windows):
        cache = {}
        results = []

        for row_key, mask_name in specifications:
            if row_key not in cache:
                cache[row_key] = bucket_from_windows(
                    selected_windows, row_key
                )
            results.append(agg(cache[row_key], S, mask_name))

        return results

    # Reconstruct the WHOLE original evaluation before producing new groups.
    reconstructed = calculate(windows)

    for record, metrics in zip(records, reconstructed):
        original = record["metrics"]

        for key in MKEYS:
            expected = original[key]
            expected = np.nan if expected is None else expected

            if not np.isclose(
                metrics[key],
                expected,
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"Grouped reconstruction mismatch: "
                    f"row={record['row']} "
                    f"ratio={record['prior']['ratio']} metric={key}: "
                    f"{metrics[key]} != {original[key]}"
                )

        if metrics["support_sha256"] != original["support_sha256"]:
            raise AssertionError(
                f"Support mismatch: {record['row']} "
                f"ratio={record['prior']['ratio']}"
            )

    # Also attach readable per-window summaries alongside the existing
    # raw errors. Raw errors, ATE and depth-frame records stay unchanged.
    for window in windows:
        if "group" not in window:
            window["group"] = scene_group(window["scene_id"], {})

        for row_key, row in window["rows"].items():
            row["metrics"] = agg(
                bucket_from_windows([window], row_key), S
            )

    groups = {}

    def add_group(scope, group_id, labels, window):
        key = (scope, group_id)
        if key not in groups:
            groups[key] = {
                "group": {"id": group_id, **labels},
                "windows": [],
            }
        groups[key]["windows"].append(window)

    for window in windows:
        labels = window["group"]
        sid = window["scene_id"]

        add_group("scene", sid, labels, window)

        environment_id = labels.get("environment_id")
        if environment_id is None:
            continue

        environment_labels = {
            "environment_id": environment_id,
            "environment": labels.get("environment"),
            "difficulty": None,
            "source": "pooled_scene_groups",
        }
        add_group(
            "environment", environment_id, environment_labels, window
        )

        difficulty = labels.get("difficulty")
        if difficulty:
            difficulty_id = json.dumps(
                [environment_id, difficulty], ensure_ascii=False
            )
            add_group(
                "environment_difficulty",
                difficulty_id,
                {**environment_labels, "difficulty": difficulty},
                window,
            )

    def make_row(scope, group, record, metrics, n_group_windows):
        n_supported = metrics["n_windows"]

        if n_supported == n_group_windows:
            support_status = "complete"
        elif n_supported == 0:
            support_status = "unavailable"
        else:
            support_status = "partial"

        return {
            "scope": scope,
            "group": group,
            "row": record["row"],
            "ratio": record["prior"]["ratio"],
            "actual_ratio": record["prior"]["actual_ratio"],
            "aggregation": (
                "environment_macro"
                if scope == "environment_macro"
                else "same_as_original_agg"
            ),
            "evaluated_windows_in_group": n_group_windows,
            "support_status": support_status,
            "metrics": metrics,
        }

    output_rows = []
    environment_metrics = []

    for (scope, _), entry in sorted(groups.items()):
        selected = entry["windows"]
        group_metrics = calculate(selected)

        for record, metrics in zip(records, group_metrics):
            output_rows.append(make_row(
                scope,
                entry["group"],
                record,
                metrics,
                len(selected),
            ))

        if scope == "environment":
            environment_metrics.append(group_metrics)

    unmapped = sorted({
        window["scene_id"]
        for window in windows
        if window["group"].get("environment_id") is None
    })

    # This checks mapping completeness over evaluated windows.
    # It does not establish full manifest/domain coverage.
    environment_complete = not unmapped and bool(environment_metrics)

    if environment_complete:
        score_keys = [
            key for key in MKEYS
            if not key.startswith("n_")
        ]

        for index, record in enumerate(records):
            # Keep whole-row support counts; only score fields become macro.
            metrics = dict(reconstructed[index])
            valid_environment_counts = {}

            for key in score_keys:
                values = np.asarray([
                    item[index][key]
                    for item in environment_metrics
                ], dtype=np.float64)

                valid = values[np.isfinite(values)]
                metrics[key] = (
                    float(valid.mean())
                    if valid.size
                    else float("nan")
                )
                valid_environment_counts[key] = int(valid.size)

            row = make_row(
                "environment_macro",
                {
                    "id": "all_mapped_environments",
                    "environment_id": None,
                    "environment": None,
                    "difficulty": None,
                    "source": "equal_weight_environment_scores",
                },
                record,
                metrics,
                len(windows),
            )
            row["n_environments"] = len(environment_metrics)
            row["n_valid_environments"] = valid_environment_counts
            output_rows.append(row)

    context = {
        key: value
        for key, value in records[0].items()
        if key not in {"row", "metrics", "prior"}
    }
    context["prior"] = {
        key: value
        for key, value in records[0]["prior"].items()
        if key not in {"ratio", "actual_ratio"}
    }

    labels_by_scene = {
        window["scene_id"]: window["group"]
        for window in windows
    }
    grouping_sha256 = hashlib.sha256(
        json.dumps(labels_by_scene, sort_keys=True).encode()
    ).hexdigest()

    return {
        "schema": GROUP_SCHEMA,
        "context": context,
        "grouping_sha256": grouping_sha256,
        "checks": {
            "whole_run_reaggregation": "passed",
            "absolute_tolerance": 1e-12,
            "environment_complete": environment_complete,
            "unmapped_scene_ids": unmapped,
        },
        "rows": output_rows,
    }


def write_group_report(stem, report):
    clean = finite_json(report)

    # Exclusive creation protects an existing sidecar during CPU backfills.
    with open(
        stem + ".groups.json", "x", encoding="utf-8"
    ) as f:
        json.dump(
            clean,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    context = clean["context"]
    data = context["data"]
    prior = context["prior"]

    common = {
        "eval_id": context["eval_id"],
        "arch": context["arch"],
        "ckpt": context["ckpt"],
        "ckpt_sha8": context["ckpt_sha8"],
        "data": data["name"],
        "role": data["role"],
        "prior": prior["kind"],
        "profile": prior["profile"],
        "noise_level": prior["level"],
        "spec": prior["spec"],
        "depth_ratio": prior["depth_ratio"],
        "frames": data["frames"],
        "stride": data["stride"],
        "K": context["K"],
        "seed": data["seed"],
        "amp": data["amp"],
    }

    row_fields = [
        "scope", "row", "ratio", "actual_ratio", "aggregation",
        "support_status", "evaluated_windows_in_group",
        "n_environments",
    ]
    group_fields = [
        "environment_id", "environment", "difficulty",
    ]
    metric_fields = MKEYS + ["support_sha256"]

    fields = (
        list(common)
        + ["group_id"]
        + group_fields
        + row_fields
        + metric_fields
        + ["n_valid_environments"]
    )

    with open(
        stem + ".groups.csv", "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in clean["rows"]:
            values = dict(common)
            values["group_id"] = row["group"]["id"]
            values.update({
                key: row["group"].get(key)
                for key in group_fields
            })
            values.update({
                key: row.get(key)
                for key in row_fields
            })
            values.update({
                key: row["metrics"].get(key)
                for key in metric_fields
            })
            values["n_valid_environments"] = json.dumps(
                row.get("n_valid_environments", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            writer.writerow(values)


#  main
def main(audit=None):
    audit = {} if audit is None else audit

    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--ckpt", default=BASE); ap.add_argument("--base_ckpt", default=BASE)
    ap.add_argument("--tag", default=""); ap.add_argument("--out_dir", default="outputs/bench/adhoc")
    ap.add_argument("--use_prior_init", action="store_true"); ap.add_argument("--num_iterations", type=int, default=None)
    ap.add_argument("--allow_flag_mismatch", action="store_true")
    ap.add_argument("--allow_missing", action="store_true", help="tolerate missing keys (pure-vision VGGT-1B base; none rows only)")
    ap.add_argument("--data_root", required=True); ap.add_argument("--data_name", default=None)
    ap.add_argument("--frames", type=int, default=10); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max_scenes", type=int, default=100); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=4242); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--prior", choices=["none", "gt", "noisy", "imu"], default="gt")
    ap.add_argument("--profile", default="inertial_consumer"); ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--spec", default="mems_consumer", choices=list(IMU_SPECS.keys()))
    ap.add_argument("--ratios", default="1.0"); ap.add_argument("--depth_ratio", type=float, default=0.0)
    ap.add_argument("--eval_depth", action="store_true"); ap.add_argument("--z_far", type=float, default=0.0)
    ap.add_argument("--dump_iters", action="store_true"); ap.add_argument("--no_copy_row", action="store_true")
    ap.add_argument("--save_glb", action="store_true")
    ap.add_argument("--visual_scenes", type=int, default=1,
                    help="Number of valid scenes to visualize; -1 means all")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb_entity", default="vpggt")
    ap.add_argument("--wandb_project", default="vpggt")
    ap.add_argument("--windows_per_scene", type=int, default=10)
    ap.add_argument("--png_depth_divisor", type=float, default=None)
    ap.add_argument("--split_role", choices=["dev", "final"], default="dev")
    ap.add_argument(
        "--scene_group_map",
        default=os.environ.get("EVAL_SCENE_GROUP_MAP", ""),
        help=(
            "Optional JSON mapping canonical scene-path prefixes "
            "to environment metadata."
        ),
    )
    args = ap.parse_args()

    group_map = load_scene_group_map(args.scene_group_map)

    if args.frames < 2 or args.stride < 1:
        ap.error("--frames must be >=2 and --stride must be >=1")
    if args.max_scenes < 1 or args.windows_per_scene < 1:
        ap.error("--max_scenes and --windows_per_scene must be positive")
    if not 0.0 <= args.depth_ratio <= 1.0:
        ap.error("--depth_ratio must lie in [0, 1]")
    if args.png_depth_divisor is not None and args.png_depth_divisor <= 0:
        ap.error("--png_depth_divisor must be positive")
    if args.allow_missing:
        ap.error(
            "--allow_missing is disabled in protocol v3.5. "
            "Use a complete checkpoint and the correct model class."
        )

    # [K] Normal evaluation uses the checkpoint's training configuration.
    checkpoint_meta = find_run_meta(args.ckpt)
    checkpoint_K = checkpoint_meta.get("flags", {}).get("camera_iterations", 4)

    if args.num_iterations is None:
        args.num_iterations = checkpoint_K
    elif args.num_iterations != checkpoint_K and not args.allow_flag_mismatch:
        raise SystemExit(
            "Evaluation K differs from training K. "
            "Use --allow_flag_mismatch only for an explicit diagnostic."
        )
    data_name = args.data_name or os.path.basename(os.path.normpath(args.data_root))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{git_rev()}-{os.getpid()}"

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(
        args.out_dir,
        f"{args.arch}__{data_name}__"
        f"f{args.frames}s{args.stride}__{eval_id}",
    )

    audit.update({
        "_path": stem + ".coverage.json",
        "schema": GROUP_SCHEMA,
        "protocol": PROTOCOL,
        "eval_id": eval_id,
        "status": "running",
        "metrics_written": False,
        "arguments": dict(vars(args)),
        "ckpt": args.ckpt,
        "active": {"stage": "model_loading"},
        "scenes": [],
    })
    write_coverage(audit)

    # ── model + hygiene
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    native_vggt = args.arch.lower() == "vggt"

    if native_vggt:
        if args.prior != "none" or args.depth_ratio != 0:
            raise SystemExit("Native VGGT only supports vision-only rows here.")
        if args.use_prior_init:
            raise SystemExit("PRC cannot be enabled on the native VGGT row.")
        if args.num_iterations != 4:
            raise SystemExit("This native VGGT evaluation path uses default K=4.")

        try:
            from vggt.models.vggt import VGGT
        except ImportError as exc:
            raise SystemExit(
                "Official VGGT package is not importable. "
                "Do not replace it with a partially loaded VPGGT."
            ) from exc

        model = VGGT()
        model.point_head = None
        model.track_head = None
    else:
        model = VPGGT(
            enable_camera=True,
            enable_depth=True,
            enable_point=False,
            use_prior_init=args.use_prior_init,
            enable_checkpoint=False,
        )

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(args.ckpt)

    if args.ckpt.endswith(".safetensors"):
        state = load_file(args.ckpt, device="cpu")
    else:
        state = torch.load(
            args.ckpt, map_location="cpu", weights_only=True
        )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    if not isinstance(state, dict) or not state:
        raise TypeError("Checkpoint is not a non-empty state_dict.")
    if not all(isinstance(k, str) and torch.is_tensor(v)
               for k, v in state.items()):
        raise TypeError("Expected a flat tensor state_dict.")

    # No base/candidate overlay.
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_unexpected = [
        key for key in unexpected
        if not key.startswith(("point_head.", "track_head."))
    ]
    if missing or bad_unexpected:
        raise SystemExit(
            "[FATAL] checkpoint mismatch\n"
            f"missing={missing}\nunexpected={bad_unexpected}"
        )
    del state

    meta = checkpoint_meta
    trained_prc = meta.get("flags", {}).get("use_prior_init")
    if (trained_prc is not None
            and bool(trained_prc) != args.use_prior_init
            and not args.allow_flag_mismatch):
        raise SystemExit(
            f"PRC flag mismatch: trained={trained_prc}, "
            f"evaluating={args.use_prior_init}"
        )

    model.to(device).eval()
    model.requires_grad_(False)

    # Evaluation-only instrumentation. It captures the actual state returned
    # by the existing PRC helper; it does not implement a second gauge formula.
    if args.use_prior_init:
        head = model.camera_head
        original_prc = getattr(head, "_prior_residual_connection", None)
        if original_prc is None:
            raise RuntimeError("Cannot capture PRC state: helper is absent.")

        def capture_prc(*positional, **keyword):
            state = original_prc(*positional, **keyword)
            if not torch.is_tensor(state) or state.shape[-1] != 9:
                raise TypeError("Unexpected PRC helper return value.")
            head.last_anchor_pose_enc = activate_pose(
                state,
                trans_act=head.trans_act,
                quat_act=head.quat_act,
                fl_act=head.fl_act,
            ).detach().clone()
            return state

        head._prior_residual_connection = capture_prc

    def infer(**kwargs):
        if native_vggt:
            if kwargs["camera_prior_index"] or kwargs["depth_prior_index"]:
                raise RuntimeError("Auxiliary inputs requested for native VGGT.")
            return model(kwargs["images"])

        head = model.camera_head
        head.last_anchor_pose_enc = None
        head.last_gauge_s = None
        head.last_t0_norm = None

        # Do not expose unavailable camera/depth values to the model.
        camera_indices = kwargs["camera_prior_index"]
        depth_indices = kwargs["depth_prior_index"]

        E = kwargs["extrinsics"]
        K_input = kwargs["intrinsics"]
        B, N = E.shape[:2]

        safe_E = torch.eye(
            4, device=E.device, dtype=E.dtype
        )[:3].reshape(1, 1, 3, 4).expand(B, N, 3, 4).clone()

        safe_K = torch.eye(
            3, device=K_input.device, dtype=K_input.dtype
        ).reshape(1, 1, 3, 3).expand(B, N, 3, 3).clone()

        if camera_indices:
            safe_E[:, camera_indices] = E[:, camera_indices]
            safe_K[:, camera_indices] = K_input[:, camera_indices]

        safe_depth = torch.zeros_like(kwargs["depth"])
        safe_mask = torch.zeros_like(kwargs["mask"])
        if depth_indices:
            safe_depth[:, depth_indices] = kwargs["depth"][:, depth_indices]
            safe_mask[:, depth_indices] = kwargs["mask"][:, depth_indices]

        kwargs.update(
            extrinsics=safe_E,
            intrinsics=safe_K,
            depth=safe_depth,
            mask=safe_mask,
        )
        return model.inference(**kwargs)

    ck_sha, base_sha = sha8(args.ckpt), sha8(args.base_ckpt)
    audit["ckpt_sha8"] = ck_sha
    backend = f"{type(model).__module__}.{type(model).__name__}"

    print(
        f"[load] backend={backend} ckpt={args.ckpt}[{ck_sha}] "
        f"missing={len(missing)} unused_extra={len(unexpected)} "
        "base_overlay=False"
    )

    all_scenes = discover_scenes(args.data_root)
    scenes = all_scenes[:args.max_scenes]

    audit["n_discovered"] = len(all_scenes)

    if not scenes:
        raise SystemExit(f"No scenes under {args.data_root}")

    scene_ids = set()
    for scene in scenes:
        sid = scene_identity(scene)
        if sid in scene_ids:
            raise ValueError(f"Repeated physical scene identity: {sid}")
        scene_ids.add(sid)

        audit["scenes"].append({
            "scene_id": sid,
            "scene": os.path.relpath(scene, args.data_root),
            "group": scene_group(sid, group_map),
            "status": "pending",
            "starts": [],
            "n_completed": 0,
        })

    write_coverage(audit)

    ratios = (
        [0.0] if args.prior == "none"
        else [float(x) for x in args.ratios.split(",")]
    )
    if args.prior != "none":
        if (not ratios or len(set(ratios)) != len(ratios)
                or any(not 0 < r <= 1 for r in ratios)):
            raise ValueError("Camera ratios must be distinct values in (0, 1].")
        ratios = sorted(ratios)

    # Preserve the existing row-key format, but never silently overwrite
    # two distinct ratios that have the same two-decimal label.
    if len({f"{r:.2f}" for r in ratios}) != len(ratios):
        raise ValueError(
            "Camera ratios collide in the existing two-decimal row keys."
        )

    partial = [r for r in ratios if 0 < r < 1]
    res = {r: new_bucket() for r in ratios}
    res_copy = {r: new_bucket() for r in partial}
    res_prior = {r: new_bucket() for r in ratios if r > 0}
    res_anchor = {}
    it_res, it_mag = {}, {}
    gauge_s, t0_norm = [], []

    n_used = 0                    # number of windows
    used_scenes = set()
    windows, glb_files = [], []
    S = args.frames
    noise_cache_key, noise_cache = None, None

    amp = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if args.amp and device == "cuda"
        else torch.amp.autocast("cuda", enabled=False)
    )

    for si, wi, scene, frames, c2w_gt, K, ids, start in iter_scene_windows(
        scenes, args, audit
    ):
        n = len(frames)
        idx = start + np.arange(S) * args.stride
        key = scene_key(scene)
        sid = scene_identity(scene)
        rel = os.path.relpath(scene, args.data_root)

        if args.prior == "noisy":
            if noise_cache_key != sid:
                prof = scale_noise_profile(SENSOR_PROFILES[args.profile], args.level)
                noise_rng = np.random.default_rng([args.seed, key, 1])
                noise_cache = corrupt_trajectory(
                    c2w_gt.copy(),
                    prof,
                    default_dt=1.0 / args.fps,
                    rng=noise_rng,
                    sample_grade=False,
                )
                noise_cache_key = sid
                print("[noise-profile]", json.dumps(prof, default=str))
            c2w_prior = np.asarray(noise_cache)[idx]

        elif args.prior == "imu":
            if not np.array_equal(ids, np.arange(n)):
                raise RuntimeError(
                    f"{scene}: non-contiguous frame IDs; IMU indexing unsafe"
                )
            noise_rng = np.random.default_rng(
                [args.seed, key, int(start), 2]
            )
            dr = window_dead_reckoning(
                scene,
                c2w_gt,
                int(idx[0]),
                int(idx[-1]),
                M=load_axis_map(),
                frame_dt=1.0 / args.fps,
                spec=args.spec,
                rng=noise_rng,
            )
            c2w_prior = np.asarray(dr)[idx - idx[0]]

        else:
            c2w_prior = c2w_gt[idx].copy()

        if c2w_prior.shape != (S, 4, 4):
            raise ValueError(f"Wrong prior shape: {c2w_prior.shape}")
        if not np.isfinite(c2w_prior).all():
            raise ValueError(f"Non-finite prior: {scene}, start={start}")

        ims, scales = prep_images([frames[i][0] for i in idx])
        _, _, H, W = ims.shape
        Ks = K[idx].copy()
        for j, (sx, sy) in enumerate(scales):
            Ks[j, 0] *= sx
            Ks[j, 1] *= sy

        gt_window = c2w_gt[idx]
        images = ims[None].to(device)
        extr = torch.from_numpy(
            closed_form_inverse_se3(c2w_prior)[:, :3][None]
        ).float().to(device)
        intr = torch.from_numpy(Ks[None]).float().to(device)

        dz = torch.zeros(1, S, H, W, 1, device=device)
        mz = torch.zeros(1, S, H, W, device=device)
        gt_dep, dep_idx = None, []

        if args.eval_depth or args.depth_ratio > 0:
            gt_dep = [
                cv2.resize(
                    read_depth(frames[i][1], args.png_depth_divisor),
                    (W, H),
                    interpolation=cv2.INTER_NEAREST,
                )
                for i in idx
            ]

        if args.depth_ratio > 0:
            dep_idx = list(range(int(round(args.depth_ratio * S))))
            depths = np.stack(gt_dep)
            valid = np.isfinite(depths) & (depths > 1e-4)
            if args.z_far > 0:
                valid &= depths < args.z_far

            for j in dep_idx:
                if not valid[j].any():
                    raise ValueError(
                        f"Declared depth prior has no valid pixels: "
                        f"{scene}, frame={idx[j]}"
                    )

            # NaN * 0 is still NaN: explicitly replace invalid values.
            clean_depths = np.where(valid, depths, 0.0).astype(np.float32)
            dz = torch.from_numpy(
                clean_depths[None, ..., None]
            ).to(device)
            mz = torch.from_numpy(
                valid[None].astype(np.float32)
            ).to(device)

        content_hash = hashlib.sha256()
        content_hash.update(ims.numpy().tobytes())
        content_hash.update(gt_window.tobytes())
        content_hash.update(Ks.tobytes())
        if gt_dep is not None:
            content_hash.update(np.stack(gt_dep).tobytes())

        window_id = f"{sid}|start={start}|f={S}|s={args.stride}"
        win = {
            "protocol": PROTOCOL,
            "eval_id": eval_id,
            "arch": args.arch,
            "ckpt_sha8": ck_sha,
            "data": data_name,
            "scene": rel,
            "scene_id": sid,
            "key": int(key),
            "window_id": window_id,
            "input_sha256": content_hash.hexdigest(),
            "start": int(start),
            "idx": idx.tolist(),
            "frame_ids": ids[idx].tolist(),
            "frame_files": [os.path.basename(frames[i][0]) for i in idx],
            "depth_idx": dep_idx,
            "condition": {
                "prior": args.prior,
                "profile": args.profile if args.prior == "noisy" else "",
                "level": args.level if args.prior == "noisy" else 0.0,
                "spec": args.spec if args.prior == "imu" else "",
                "depth_ratio": args.depth_ratio,
            },
            "rows": {},
            "diagnostics": {},
        }

        win.update({
            "record_schema": GROUP_SCHEMA,
            "ckpt": args.ckpt,
            "split_role": args.split_role,
            "seed": args.seed,
            "frames": S,
            "stride": args.stride,
            "fps": args.fps,
            "K": args.num_iterations,
            "eval_depth": args.eval_depth,
            "z_far": args.z_far,
            "amp": bool(args.amp and device == "cuda"),
            "flags": {
                "use_prior_init": args.use_prior_init,
                "backend": backend,
                "base_overlay": False,
            },
            "group": audit["scenes"][si]["group"],
            "status": "ok",
        })

        def to_c2w(pe):
            # Metric decoding is independent of network autocast.
            pe_cpu = pe.detach().to(device="cpu", dtype=torch.float64)
            ei, _ = pose_encoding_to_extri_intri(pe_cpu, (H, W))
            hom = np.tile(np.eye(4), (S, 1, 1))
            hom[:, :3] = ei[0].numpy()
            return np.linalg.inv(hom)

        def add_pose(bucket, row_key, estimate, anchors, prior_only=False):
            rot, tra, pairs = pairwise_errors(gt_window, estimate)

            if prior_only:
                selected = pair_masks(pairs, anchors, S)["AA"]
                rot, tra, pairs = (
                    rot[selected], tra[selected], pairs[selected]
                )
                ate = ate_rmse(estimate[anchors], gt_window[anchors])
            else:
                ate = ate_rmse(estimate, gt_window)

            bucket["rot"].append(rot)
            bucket["tra"].append(tra)
            bucket["pairs"].append(pairs)
            bucket["cam"].append(np.asarray(anchors, dtype=np.int64))
            bucket["ate"].append(ate)
            bucket["window_ids"].append(window_id)
            bucket["scene_ids"].append(sid)

            win["rows"][row_key] = {
                "cam_idx": anchors,
                "pairs": pairs.tolist(),
                "rot": _jsonable(rot),
                # Raw translation errors remain direction-sensitive.
                "tra": _jsonable(tra),
                "ATE": ate,
            }

        c2w_vis = None
        if partial and not args.no_copy_row:
            with torch.no_grad(), amp:
                visual_prediction = infer(
                    images=images,
                    extrinsics=extr,
                    intrinsics=intr,
                    depth=dz,
                    mask=mz,
                    depth_prior_index=dep_idx,
                    camera_prior_index=[],
                    num_iterations=args.num_iterations,
                )
            c2w_vis = to_c2w(visual_prediction["pose_enc"])
            del visual_prediction

        for r in ratios:
            cam_idx = list(range(int(round(r * S))))

            with torch.no_grad(), amp:
                pred = infer(
                    images=images,
                    extrinsics=extr,
                    intrinsics=intr,
                    depth=dz,
                    mask=mz,
                    depth_prior_index=dep_idx,
                    camera_prior_index=cam_idx,
                    num_iterations=args.num_iterations,
                )

            c2w_pred = to_c2w(pred["pose_enc"])
            row_key = f"final@{r:.2f}"
            add_pose(res[r], row_key, c2w_pred, cam_idx)

            if args.eval_depth:
                if "depth" not in pred:
                    raise RuntimeError("Depth evaluation requested, no depth output.")
                dp = pred["depth"][0, ..., 0].float().cpu().numpy()
                depth_rows = []

                for j in range(S):
                    metrics = depth_metrics(dp[j], gt_dep[j], args.z_far)
                    if metrics is None:
                        depth_rows.append(None)
                        continue

                    ar, delta = metrics
                    res[r]["ar"].append(ar)
                    res[r]["dl"].append(delta)

                    supplied = j in dep_idx
                    if not supplied:
                        res[r]["ar_u"].append(ar)
                        res[r]["dl_u"].append(delta)

                    depth_rows.append({
                        "frame_index": j,
                        "supplied": supplied,
                        "AbsRel": ar,
                        "d125": delta,
                    })

                win["rows"][row_key]["depth_frames"] = depth_rows

            if r > 0:
                # The input-only row uses only actually supplied anchors.
                add_pose(
                    res_prior[r],
                    f"prior@{r:.2f}",
                    c2w_prior,
                    cam_idx,
                    prior_only=True,
                )

            anchor_pe = getattr(
                model.camera_head, "last_anchor_pose_enc", None
            )
            if args.use_prior_init and cam_idx:
                if anchor_pe is None:
                    raise RuntimeError("PRC enabled but no anchor state was captured.")
                bucket = res_anchor.setdefault(r, new_bucket())
                add_pose(
                    bucket,
                    f"anchor@{r:.2f}",
                    to_c2w(anchor_pe),
                    cam_idx,
                )

            if 0 < r < 1 and c2w_vis is not None:
                copied = copy_on_anchors(c2w_vis, c2w_prior, cam_idx)
                if copied is None:
                    win["diagnostics"][f"copy@{r:.2f}"] = (
                        "undefined: insufficient/degenerate anchor geometry"
                    )
                else:
                    add_pose(
                        res_copy[r], f"copy@{r:.2f}", copied, cam_idx
                    )

            if args.dump_iters:
                pose_list = pred.get("pose_enc_list")
                if pose_list is None or len(pose_list) != args.num_iterations:
                    raise RuntimeError("Unexpected camera-iteration outputs.")

                previous_t = None
                for li, pe in enumerate(pose_list):
                    tag = f"IT{li}"
                    bucket = it_res.setdefault((r, tag), new_bucket())
                    add_pose(
                        bucket, f"{tag}@{r:.2f}", to_c2w(pe), cam_idx
                    )

                    current_t = pe[0, :, :3].float().cpu().numpy()
                    if r == ratios[-1]:
                        it_mag.setdefault(tag, []).append(
                            float(np.linalg.norm(current_t, axis=-1).mean())
                        )
                        if previous_t is not None:
                            reference_t = previous_t
                            delta_tag = f"D{li}"
                            if li == 1 and anchor_pe is not None:
                                reference_t = (
                                    anchor_pe[0, :, :3].float().cpu().numpy()
                                )
                                delta_tag = "D1_after_anchor"
                            it_mag.setdefault(delta_tag, []).append(
                                float(np.linalg.norm(
                                    current_t - reference_t, axis=-1
                                ).mean())
                            )
                    previous_t = current_t

                if r == ratios[-1]:
                    gs = getattr(model.camera_head, "last_gauge_s", None)
                    t0 = getattr(model.camera_head, "last_t0_norm", None)
                    if gs is not None:
                        gauge_s.append(float(torch.as_tensor(gs).float().mean()))
                    if t0 is not None:
                        t0_norm.append(float(torch.as_tensor(t0).float().mean()))

            # First window of each selected scene; same policy for all methods.
            if (args.save_glb and wi == 0
                    and (args.visual_scenes < 0
                         or len(used_scenes) < args.visual_scenes)):
                from vpggt.utils.misc import select_first_batch
                from visual_util import (
                    get_world_points_from_depth, predictions_to_glb
                )

                glb_dir = os.path.join(args.out_dir, "glb", eval_id)
                os.makedirs(glb_dir, exist_ok=True)
                glb_path = os.path.join(
                    glb_dir,
                    f"scene-{key}_start-{start}_ratio-{r:.3f}.glb",
                )

                pred["images"] = images
                pred_0 = select_first_batch(
                    pred, weight_dtype=torch.float32
                )
                get_world_points_from_depth(pred_0)
                glb = predictions_to_glb(
                    pred_0,
                    conf_thres=0.0,
                    filter_by_frames="All",
                    mask_white_bg=False,
                    show_cam=True,
                    mask_sky=False,
                    target_dir=glb_dir,
                    prediction_mode="Predicted Depth",
                )
                glb.export(file_obj=glb_path)
                glb_files.append(glb_path)
                del glb, pred_0

            del pred

        windows.append(win)
        used_scenes.add(sid)
        n_used += 1
        print(
            f"[scene {si + 1}/{len(scenes)} window {wi + 1}] "
            f"{rel} start={start}"
        )

    if n_used == 0:
        raise SystemExit("No valid evaluation windows; no result is published.")

    # Reporting-only consistency checks.
    if len(windows) != n_used:
        raise AssertionError("Window list and n_used disagree.")

    if sum(s["n_completed"] for s in audit["scenes"]) != n_used:
        raise AssertionError("Coverage completion count and n_used disagree.")

    for entry in audit["scenes"]:
        if entry["status"] not in {"ok", "skipped_gt"}:
            raise AssertionError(
                f"Unfinished scene in completed evaluation: "
                f"{entry['scene_id']} ({entry['status']})"
            )
        if entry["n_completed"] != len(entry["starts"]):
            raise AssertionError(
                f"Coverage window-plan mismatch: {entry['scene_id']}"
            )

    window_digest = hashlib.sha256(
        json.dumps([
            (w["window_id"], w["input_sha256"])
            for w in windows
        ], sort_keys=True).encode()
    ).hexdigest()

    # ── report
    flags = {
        "use_prior_init": args.use_prior_init,
        "backend": backend,
        "base_overlay": False,
    }
    train_K = meta.get("flags", {}).get("camera_iterations")
    hdr = (f"\nprotocol={PROTOCOL} eval_id={eval_id} arch={args.arch} ckpt={args.ckpt}[{ck_sha}] base={args.base_ckpt}[{base_sha}] tag=\"{args.tag}\""
           f"\n  flags anchor={int(args.use_prior_init)} K={args.num_iterations} train_K={train_K} prior={args.prior}"
           + (f" profile={args.profile} level={args.level}" if args.prior == "noisy" else "") + (f" spec={args.spec}" if args.prior == "imu" else "")
           + f" depth_ratio={args.depth_ratio}\n  data={data_name} root={args.data_root} frames={S} stride={args.stride} seed={args.seed} scenes={len(used_scenes)}/{len(scenes)} windows={n_used} amp={int(args.amp)}"
           + (f"\n  train_meta exp={meta.get('exp_name')} git={meta.get('git')} flags={meta.get('flags')}" if meta else ""))
    cols = f"{'row':>10} {'RRA@2':>7} {'RRA@5':>7} {'RRA@15':>7} {'RTA@2':>7} {'RTA@5':>7} {'RTA@15':>7} {'AUC@15':>7} {'AUC@30':>7} {'nR':>6} {'nT':>6} {'ATE':>8} {'AbsRel':>7} {'d1.25':>7}"
    fmt = lambda tag, m: (f"{tag:>10} {m['RRA2']:>7.2f} {m['RRA5']:>7.2f} {m['RRA15']:>7.2f} {m['RTA2']:>7.2f} {m['RTA5']:>7.2f} {m['RTA15']:>7.2f} "
                          f"{m['AUC15']:>7.2f} {m['AUC30']:>7.2f} {m['n_pairs_R']:>6} {m['n_pairs_T']:>6} {m['ATE']:>8.4f} {m['AbsRel']:>7.3f} {m['d125']:>7.2f}")
    lines, records = [hdr, cols], []

    def emit(row, m, ratio):
        records.append({"protocol": PROTOCOL, "eval_id": eval_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "arch": args.arch,
                        "ckpt": args.ckpt, "ckpt_sha8": ck_sha, "base_ckpt": args.base_ckpt, "base_sha8": base_sha, "tag": args.tag,
                        "git": git_rev(), "flags": flags, "K": args.num_iterations, "train_K": train_K, "train_meta": meta,
                        "data": {
                            "name": data_name,
                            "root": args.data_root,
                            "role": args.split_role,
                            "frames": S,
                            "stride": args.stride,
                            "seed": args.seed,
                            "fps": args.fps,
                            "time_source": "declared_nominal_fps",
                            "z_far": args.z_far,
                            "png_depth_divisor": args.png_depth_divisor,
                            "max_scenes": args.max_scenes,
                            "windows_per_scene": args.windows_per_scene,
                            "n_used": len(used_scenes),
                            "n_windows": n_used,
                            "window_digest": window_digest,
                            "amp": bool(args.amp and device == "cuda"),
                            "preprocessing": "width518_height_round14_bicubic",
                            "camera_selection": "prefix",
                            "depth_selection": "prefix",
                            "depth_alignment": "per_frame_median",
                            "pose_metrics": "sign_free_primary_and_directed_diagnostic",
                            "eval_source_sha8": sha8(__file__),
                        },
                        "prior": {"kind": args.prior, "profile": args.profile if args.prior == "noisy" else "",
                                  "level": args.level if args.prior == "noisy" else 0.0, "spec": args.spec if args.prior == "imu" else "",
                                  "ratio": ratio, "depth_ratio": args.depth_ratio,
                                  "actual_ratio": int(round(ratio * S)) / S,
                                  "actual_depth_ratio": int(round(args.depth_ratio * S)) / S},
                        "row": row, "metrics": m})

    for r in ratios:
        m = agg(res[r], S)
        lines.append(fmt(f"{r:.2f}", m))
        emit("final", m, r)

        if 0 < r < 1:
            for bucket_name in ("AA", "AU", "UU"):
                m = agg(res[r], S, bucket_name)
                lines.append(fmt(f"{r:.2f}:{bucket_name}", m))
                emit(f"final:{bucket_name}", m, r)

            if res_copy[r]["rot"]:
                m = agg(res_copy[r], S)
                lines.append(fmt(f"copy{r:.2f}", m))
                emit("copy", m, r)
                for bucket_name in ("AA", "AU", "UU"):
                    m = agg(res_copy[r], S, bucket_name)
                    emit(f"copy:{bucket_name}", m, r)

        if r in res_prior:
            m = agg(res_prior[r], S)
            lines.append(fmt(f"prior{r:.2f}", m))
            emit("prior", m, r)

        if r in res_anchor:
            m = agg(res_anchor[r], S)
            lines.append(fmt(f"anchor{r:.2f}", m))
            emit("anchor", m, r)
            if 0 < r < 1:
                for bucket_name in ("AA", "AU", "UU"):
                    m = agg(res_anchor[r], S, bucket_name)
                    emit(f"anchor:{bucket_name}", m, r)

    if args.dump_iters:
        for (ratio, iteration), bucket in sorted(it_res.items()):
            m = agg(bucket, S)
            lines.append(fmt(f"{iteration}@{ratio:.2f}", m))
            emit(iteration, m, ratio)
        lines.append("# iter-mag: " + " ".join(f"{k}|t|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("IT")))
        lines.append("# iter-del: " + " ".join(f"{k}|d|={np.mean(v):.4f}" for k, v in sorted(it_mag.items()) if k.startswith("D")))
        if gauge_s:
            g = np.asarray(gauge_s); t0 = np.asarray(t0_norm) if t0_norm else np.asarray([np.nan])
            lines.append(f"# gauge-s: med={np.median(g):.3f} p10={np.percentile(g, 10):.3f} p90={np.percentile(g, 90):.3f} n={len(g)} | IT0 |t_0|: med={np.nanmedian(t0):.4f}")
            records[-1]["metrics"]["gauge_s_med"] = float(np.median(g)); records[-1]["metrics"]["t0_norm_med"] = float(np.nanmedian(t0))

    txt = "\n".join(lines)
    print(txt)

    audit["active"] = {"stage": "grouped_aggregation"}
    grouped_report = build_group_report(windows, records, S)

    print(
        "[groups] Whole-run reconstruction matches original metrics "
        "(atol=1e-12; support hashes exact)."
    )

    unmapped = grouped_report["checks"]["unmapped_scene_ids"]
    if unmapped:
        print(
            f"[groups WARNING] {len(unmapped)} evaluated scenes have "
            "no environment mapping. Scene results are complete; "
            "environment-macro is not published."
        )

    audit["active"] = {"stage": "write_results"}

    with open(stem + ".txt", "a", encoding="utf-8") as f:
        f.write(txt + "\n")

    with open(stem + ".jsonl", "a", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, sort_keys=True, default=str) + "\n"
            )

    with open(
        stem + ".windows.jsonl", "a", encoding="utf-8"
    ) as f:
        for window in windows:
            f.write(json.dumps(window, default=str) + "\n")

    write_group_report(stem, grouped_report)

    audit.update({
        "status": "complete",
        "metrics_written": True,
        "active": None,
        "grouping_checks": grouped_report["checks"],
    })
    write_coverage(audit)

    print(
        f"[out] {stem}\n"
        f"  original: .txt / .jsonl / .windows.jsonl\n"
        f"  grouped:  .groups.json / .groups.csv\n"
        f"  coverage: .coverage.json\n"
        f"  rows={len(records)} windows={len(windows)} "
        f"grouped_rows={len(grouped_report['rows'])}"
    )

    # [LOG / VIS] begin
    if args.wandb:
        audit["active"] = {"stage": "wandb"}
        import wandb

        state_path = os.path.join(
            os.path.dirname(os.path.abspath(args.ckpt)),
            "train_state.json",
        )
        checkpoint_step = 0
        if os.path.isfile(state_path):
            with open(state_path, "r") as f:
                checkpoint_step = json.load(f).get("global_step", 0)

        training_run_id = meta.get("wandb_run_id")
        evaluation_run_id = (
            f"{training_run_id}-eval"
            if training_run_id else f"eval-{args.arch}-{ck_sha}"
        )

        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            id=evaluation_run_id,
            resume="allow",
            name=f"{meta.get('exp_name', args.arch)}-eval",
            job_type="eval",
        )
        run.define_metric("checkpoint_step")
        run.define_metric("eval/*", step_metric="checkpoint_step")

        condition = args.prior
        if args.prior == "noisy":
            condition += f"-{args.profile}-level{args.level:g}"
        elif args.prior == "imu":
            condition += f"-{args.spec}"

        prefix = (
            f"{data_name}/f{S}s{args.stride}/K{args.num_iterations}/"
            f"seed{args.seed}/{condition}/depth{args.depth_ratio:g}"
        )

        values = {"checkpoint_step": checkpoint_step}
        for record in records:
            row_prefix = (
                f"eval/{prefix}/{record['row']}/"
                f"ratio{record['prior']['ratio']:g}"
            )
            for name, value in record["metrics"].items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    if np.isfinite(value):
                        values[f"{row_prefix}/{name}"] = float(value)

        run.log(values)

        artifact = wandb.Artifact(
            f"evaluation-{eval_id}",
            type="evaluation",
            metadata={
                "checkpoint_sha8": ck_sha,
                "checkpoint_step": checkpoint_step,
                "protocol": PROTOCOL,
                "arguments": vars(args),
            },
        )
        artifact.add_file(stem + ".txt")
        artifact.add_file(stem + ".jsonl")
        artifact.add_file(stem + ".windows.jsonl")
        artifact.add_file(stem + ".groups.json")
        artifact.add_file(stem + ".groups.csv")
        artifact.add_file(stem + ".coverage.json")

        for path in glb_files:
            artifact.add_file(
                path,
                name=os.path.join("glb", os.path.basename(path)),
            )
            run.log({
                "checkpoint_step": checkpoint_step,
                f"eval_media/{prefix}": wandb.Object3D(path),
            })

        run.log_artifact(artifact)
        run.finish()
        audit["active"] = None
    # [LOG / VIS] end


if __name__ == "__main__":
    audit = {}

    try:
        main(audit)
    except BaseException as exc:
        if audit.get("_path"):
            audit["status"] = (
                "failed_after_metrics"
                if audit.get("metrics_written")
                else "failed"
            )
            audit["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }

            active = audit.get("active") or {}
            active_scene = active.get("scene_id")

            if active_scene is not None:
                for entry in audit.get("scenes", []):
                    if entry["scene_id"] == active_scene:
                        entry["status"] = "failed"
                        entry["error"] = dict(audit["error"])

            try:
                write_coverage(audit)
            except Exception as report_error:
                print(
                    f"[coverage ERROR] {report_error}",
                    file=sys.stderr,
                )

        raise