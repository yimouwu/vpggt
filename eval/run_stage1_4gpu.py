#!/usr/bin/env python3
"""Four-GPU scheduling for the unchanged C1/C2 Stage-1 dev-main evaluator."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]

RUNS = {
    "C1": (
        "outputs/abl-C1-omnivggt-noisy-g3-b24a4-alloc1/"
        "checkpoint-epoch-2/model.safetensors",
        "",
    ),
    "C2": (
        "outputs/abl-C2-prc-full-g3-b24a4-alloc1/"
        "checkpoint-epoch-2/model.safetensors",
        "--use_prior_init",
    ),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def option(cmd, name):
    # The suite intentionally repeats some options; argparse uses the last.
    values = [
        cmd[i + 1] for i in range(len(cmd) - 1)
        if cmd[i] == name
    ]
    require(bool(values), f"Missing argument: {name}")
    return values[-1]


def checkpoint_meta(path):
    directory = Path(path).parent
    for _ in range(3):
        candidate = directory / "vpggt_meta.json"
        if candidate.is_file():
            return candidate, json.loads(candidate.read_text())
        directory = directory.parent
    raise RuntimeError(f"No vpggt_meta.json found for {path}")


def check_hashes(mapping):
    for path, expected in mapping.items():
        require(
            Path(path).is_file() and sha256(path) == expected,
            f"Frozen input/source changed: {path}",
        )


def job_ratios(job):
    cmd = job["cmd"]
    if option(cmd, "--prior") == "none":
        return [0.0]
    return sorted(float(x) for x in option(cmd, "--ratios").split(","))


def validate_job(job):
    out = Path(job["out"])
    coverage_files = list(out.glob("*.coverage.json"))
    require(len(coverage_files) == 1, f"{out}: expected one coverage file")

    cp = coverage_files[0]
    coverage = json.loads(cp.read_text())
    counts = coverage["counts"]

    require(
        coverage["status"] == "complete"
        and coverage["metrics_written"],
        f"{out}: evaluation is not complete",
    )
    require(
        counts["scenes_failed"] == 0
        and counts["scenes_ok"] + counts["scenes_skipped_gt"]
        == counts["scenes_selected"],
        f"{out}: incomplete scene coverage",
    )
    require(
        coverage["n_discovered"] == counts["scenes_selected"]
        == int(option(job["cmd"], "--max_scenes")),
        f"{out}: not a full-domain evaluation",
    )
    nw = counts["windows_completed"]
    require(
        nw > 0 and nw == counts["windows_planned"],
        f"{out}: incomplete window coverage",
    )

    stem = str(cp)[:-len(".coverage.json")]
    for suffix in (
        ".txt", ".jsonl", ".windows.jsonl",
        ".groups.json", ".groups.csv",
    ):
        require(Path(stem + suffix).is_file(), f"Missing {stem + suffix}")

    records = [
        json.loads(line)
        for line in Path(stem + ".jsonl").read_text().splitlines()
        if line.strip()
    ]
    require(bool(records), f"{out}: no aggregate records")

    for r in records:
        require(
            r["protocol"] == "v3.5"
            and r["arch"] == job["arch"]
            and r["ckpt_sha8"] == job["ckpt_sha8"]
            and r["K"] == 4
            and r["data"]["role"] == "dev"
            and r["data"]["frames"] == 10
            and r["data"]["stride"] == 3
            and r["data"]["seed"] == 4242
            and r["flags"]["use_prior_init"] == (job["arch"] == "C2"),
            f"{out}: checkpoint/protocol mismatch",
        )

    lookup = {
        (float(r["prior"]["ratio"]), r["row"]): r
        for r in records
    }
    require(len(lookup) == len(records), f"{out}: duplicate aggregate rows")

    raw_keys = set()
    for ratio in job_ratios(job):
        names = ["final", "IT0", "IT1", "IT2", "IT3"]
        if ratio > 0:
            names.append("prior")
            if job["arch"] == "C2":
                names.append("anchor")

        final = lookup[(ratio, "final")]["metrics"]
        for name in names:
            require((ratio, name) in lookup, f"{out}: missing {name}@{ratio}")
            metrics = lookup[(ratio, name)]["metrics"]
            require(
                metrics["n_windows"] == nw
                and metrics["support_sha256"] == final["support_sha256"],
                f"{out}: incomplete iteration/prior support",
            )
            raw_keys.add(f"{name}@{ratio:.2f}")

    seen = set()
    with Path(stem + ".windows.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            w = json.loads(line)
            require(w["window_id"] not in seen, f"{out}: repeated window")
            seen.add(w["window_id"])
            require(
                raw_keys.issubset(w["rows"]),
                f"{out}: missing raw iteration/prior rows",
            )
    require(len(seen) == nw, f"{out}: raw window count mismatch")

    group_report = json.loads(Path(stem + ".groups.json").read_text())
    require(
        group_report["checks"]["whole_run_reaggregation"] == "passed",
        f"{out}: grouped reconstruction did not pass",
    )


def validate_pairing(jobs):
    """Check paired content and saved input-prior errors across C1/C2."""
    groups = {}
    for job in jobs:
        cmd = job["cmd"]
        key = tuple(option(cmd, x) for x in (
            "--data_name", "--prior", "--depth_ratio", "--ratios",
        ))
        groups.setdefault(key, {})[job["arch"]] = job

    n_checked = 0
    for key, pair in groups.items():
        require(set(pair) == {"C1", "C2"}, f"Unpaired job: {key}")
        p1 = next(Path(pair["C1"]["out"]).glob("*.windows.jsonl"))
        p2 = next(Path(pair["C2"]["out"]).glob("*.windows.jsonl"))

        with p1.open() as f1, p2.open() as f2:
            for left, right in itertools.zip_longest(f1, f2):
                require(left is not None and right is not None,
                        f"Unequal window counts: {key}")
                a, b = json.loads(left), json.loads(right)
                for field in ("window_id", "input_sha256", "depth_idx"):
                    require(a[field] == b[field],
                            f"Unpaired {field}: {key}")

                for row_key, row in a["rows"].items():
                    if not row_key.startswith("prior@"):
                        continue
                    other = b["rows"][row_key]
                    for field in ("cam_idx", "pairs", "rot", "tra"):
                        require(row[field] == other[field],
                                f"Input-prior mismatch: {key}/{row_key}")
                n_checked += 1

    return {"paired_jobs": len(groups), "paired_windows": n_checked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--manifest", default="configs/eval_stage1_domains.txt")
    ap.add_argument("--base", default="checkpoints/OmniVGGT.safetensors")
    ap.add_argument("--amp", type=int, choices=(0, 1), default=0)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    os.chdir(REPO)
    root = Path(args.bench).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # Prevent two schedulers from operating on this root.
    lock = (root / ".scheduler.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    require(gpus and len(gpus) == len(set(gpus)), "Invalid GPU list")

    settings = {
        "BASE": str(Path(args.base).resolve()),
        "EVAL_MANIFEST": str(Path(args.manifest).resolve()),
        "EVAL_PART": "main",
        "RUN_TEST": "0",
        "NONE_ONLY": "0",
        "AMP": str(args.amp),
        "WINDOWS_PER_SCENE": "10",
        "EVAL_SEED": "4242",
        "WANDB_EVAL": "0",
        "SAVE_GLB": "0",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "EVAL_SCENE_GROUP_MAP": os.environ.get("EVAL_SCENE_GROUP_MAP", ""),
        "TAG": "trained-C1-C2-epoch2-dev-main",
    }

    env = os.environ.copy()
    for key in (
        "MAX_SCENES", "EPOCH", "PYTORCH_ALLOC_CONF",
        "CUDA_LAUNCH_BLOCKING", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    ):
        env.pop(key, None)
    env.update(settings)

    plan_path = root / "plan.json"

    if not plan_path.exists():
        (root / "plans").mkdir(exist_ok=True)
        input_files = {
            Path(settings["BASE"]), Path(settings["EVAL_MANIFEST"])
        }
        if settings["EVAL_SCENE_GROUP_MAP"]:
            input_files.add(Path(settings["EVAL_SCENE_GROUP_MAP"]).resolve())

        jobs = []
        for arch, (ckpt, flags) in RUNS.items():
            ckpt_path = REPO / ckpt
            require(ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}")
            mp, meta = checkpoint_meta(ckpt_path)
            trained = meta.get("flags", {})
            require(
                trained.get("camera_iterations") == 4
                and trained.get("use_prior_init") == (arch == "C2"),
                f"{arch}: inspect checkpoint metadata; flags={trained}",
            )
            input_files.update((ckpt_path, mp))
            ck_sha = sha256(ckpt_path)[:8]
            print(f"[checkpoint] {arch} {ck_sha} {ckpt}", flush=True)

            result = subprocess.run(
                [
                    "bash", "vpggt/scripts/eval_suite.sh",
                    arch, ckpt, flags, str(root / "plans" / arch),
                ],
                env={**env, "DRY_RUN": "1"},
                text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            (root / "plans" / f"{arch}.log").write_text(result.stdout)
            require(
                result.returncode == 0,
                f"Dry-run failed; inspect {root}/plans/{arch}.log",
            )

            commands = [
                shlex.split(line[4:])
                for line in result.stdout.splitlines()
                if line.startswith("CMD ")
            ]
            require(commands, f"No commands generated for {arch}")

            for cmd in commands:
                cmd[0] = sys.executable
                jid = f"job-{len(jobs):03d}-{arch}"
                out = root / "results" / jid
                cmd[cmd.index("--out_dir") + 1] = str(out)

                ratios = (
                    [0.0] if option(cmd, "--prior") == "none"
                    else [float(x) for x in option(cmd, "--ratios").split(",")]
                )
                forwards = len(ratios) + int(any(0 < r < 1 for r in ratios))
                jobs.append({
                    "id": jid, "arch": arch, "cmd": cmd,
                    "out": str(out), "ckpt_sha8": ck_sha,
                    "weight": int(option(cmd, "--max_scenes")) * forwards,
                })

        code_files = {
            REPO / "eval/eval_prior_pose.py",
            REPO / "eval/make_tables.py",
            REPO / "vpggt/scripts/eval_suite.sh",
        }
        for folder in ("vpggt", "vggt"):
            if (REPO / folder).is_dir():
                code_files.update((REPO / folder).rglob("*.py"))

        plan = {
            "settings": settings,
            "code": {str(p): sha256(p) for p in sorted(code_files)},
            "inputs": {str(p): sha256(p) for p in sorted(input_files)},
            "jobs": jobs,
        }
        save_json(plan_path, plan)
    else:
        plan = json.loads(plan_path.read_text())
        require(plan["settings"] == settings,
                "Resume settings differ from the saved plan")

    check_hashes(plan["code"])
    check_hashes(plan["inputs"])
    jobs = plan["jobs"]
    print(f"[plan] {len(jobs)} jobs; GPUs={gpus}; AMP={args.amp}", flush=True)

    if args.plan_only:
        print(f"[plan-only] Inspect {root}/plans and {plan_path}")
        return

    subprocess.run(
        [
            sys.executable, "-c",
            "import torch; "
            f"assert torch.cuda.device_count() == {len(gpus)}; "
            "print([torch.cuda.get_device_name(i) "
            "for i in range(torch.cuda.device_count())])",
        ],
        env={**env, "CUDA_VISIBLE_DEVICES": ",".join(gpus)},
        check=True,
    )

    pending = []
    for job in jobs:
        out = Path(job["out"])
        if (out / "done.json").is_file():
            validate_job(job)
            print(f"[reuse] {job['id']}", flush=True)
        else:
            if out.exists():
                failed = root / "failed"
                failed.mkdir(exist_ok=True)
                shutil.move(str(out), str(failed / f"{out.name}-{time.time_ns()}"))
            pending.append(job)

    pending.sort(key=lambda j: -j["weight"])
    active, failures = {}, []

    try:
        while active or (pending and not failures):
            for gpu in gpus:
                if gpu in active or not pending or failures:
                    continue
                check_hashes(plan["code"])
                job = pending.pop(0)
                out = Path(job["out"])
                out.mkdir(parents=True)
                save_json(out / "job.json", job)
                log = (out / "worker.log").open("w", buffering=1)
                log.write(shlex.join(job["cmd"]) + "\n")
                log.flush()
                process = subprocess.Popen(
                    job["cmd"],
                    env={**env, "CUDA_VISIBLE_DEVICES": gpu},
                    stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active[gpu] = (process, log, job, time.monotonic())
                print(f"[start] GPU={gpu} {job['id']} -> {out}", flush=True)

            for gpu in list(active):
                process, log, job, start = active[gpu]
                rc = process.poll()
                if rc is None:
                    continue
                log.close()
                del active[gpu]
                seconds = time.monotonic() - start

                try:
                    require(rc == 0, f"Evaluator exit code {rc}")
                    validate_job(job)
                    save_json(Path(job["out"]) / "done.json", {
                        "gpu": gpu, "seconds": seconds,
                        "checkpoint": job["ckpt_sha8"],
                    })
                    print(f"[done] {job['id']} {seconds:.1f}s", flush=True)
                except Exception as exc:
                    failures.append({"job": job["id"], "error": str(exc)})
                    print(f"[failed] {job['id']}: {exc}", flush=True)

            time.sleep(1)
    finally:
        for process, log, _, _ in active.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process, log, _, _ in active.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()

    if failures:
        save_json(root / "failures.json", failures)
        raise RuntimeError(
            "Some jobs failed. Running jobs were allowed to finish; "
            "new jobs were not launched. Inspect logs, then rerun."
        )

    check_hashes(plan["code"])
    check_hashes(plan["inputs"])
    pairing = validate_pairing(jobs)
    save_json(root / "pairing.json", pairing)

    subprocess.run(
        [
            sys.executable, "-u", "eval/make_tables.py",
            "--bench", str(root / "results"),
            "--out", str(root / "tables"),
        ],
        env=env, check=True,
    )
    save_json(root / "COMPLETE.json", {
        "jobs": len(jobs), "pairing": pairing,
    })
    print(f"[ALL DONE] {root}", flush=True)


if __name__ == "__main__":
    main()