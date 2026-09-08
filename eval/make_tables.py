#!/usr/bin/env python3
"""The ONLY place tables are made (protocol v3.4). Reads the aggregate *.jsonl under --bench (not *.windows.jsonl).
Identity = (protocol, arch, ckpt_sha8, base_sha8, flags, data, frames, stride, seed, K, prior kind/profile/level/spec/
ratio/depth_ratio, row). Same identity + different metrics = a re-run after a code change: latest wins, listed in
duplicates.txt. Every arch must map to ONE checkpoint: ambiguous archs stop the script unless --pin ARCH=SHA8."""
import argparse, csv, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.eval_prior_pose import PROTOCOL


def ident(r):
    p, d = r["prior"], r["data"]
    return (r.get("protocol"), r["arch"], r["ckpt_sha8"], r["base_sha8"], json.dumps(r.get("flags", {}), sort_keys=True), d["name"],
            d["frames"], d["stride"], d["seed"], r["K"], p["kind"], p["profile"], p["level"], p["spec"], p["ratio"], p["depth_ratio"], r["row"])

def cond(r):
    p = r["prior"]
    return {"none": "none", "gt": "gt", "noisy": f"noisy@{p['level']:g}", "imu": f"imu@{p['spec']}"}[p["kind"]]

def load(bench, protocol):
    recs, dups, skipped = {}, [], 0
    for f in sorted(glob.glob(os.path.join(bench, "**", "*.jsonl"), recursive=True)):
        if f.endswith(".windows.jsonl"): continue
        for line in open(f):
            if not line.strip(): continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            if r.get("protocol") != protocol: skipped += 1; continue
            k = ident(r)

            if k in recs:
                old_metrics = json.dumps(
                    recs[k]["metrics"], sort_keys=True
                )
                new_metrics = json.dumps(
                    r["metrics"], sort_keys=True
                )
                if old_metrics != new_metrics:
                    raise RuntimeError(
                        f"Conflicting repeated evaluation: "
                        f"arch={r['arch']}, checkpoint={r['ckpt_sha8']}, "
                        f"data={r['data']['name']}, row={r['row']}. "
                        "Keep the runs in separate directories and select explicitly."
                    )
                continue

            recs[k] = r
    return list(recs.values()), dups, skipped

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="outputs/bench"); ap.add_argument("--out", default="outputs/bench/tables")
    ap.add_argument("--protocol", default=PROTOCOL); ap.add_argument("--pin", nargs="*", default=[], help="ARCH=SHA8 ...")
    ap.add_argument("--data", default="v2"); ap.add_argument("--frames", type=int, default=10); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--ref_arch", default="omnivggt")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    recs, dups, skipped = load(a.bench, a.protocol)
    if not recs: raise SystemExit(f"no records with protocol={a.protocol} ({skipped} older records skipped)")
    with open(os.path.join(a.out, "duplicates.txt"), "w") as f:
        f.write(f"{skipped} records of other protocols skipped\n" + "\n".join(map(str, dups)) + ("\n" if dups else ""))
    if dups: print(f"[warn] {len(dups)} identities re-run with different metrics (latest kept) -> duplicates.txt")

    pins = dict(kv.split("=") for kv in a.pin); by_arch = {}
    for r in recs: by_arch.setdefault(r["arch"], set()).add(r["ckpt_sha8"])
    for arch, shas in by_arch.items():
        if arch in pins: continue
        if len(shas) == 1: pins[arch] = next(iter(shas))
        else: raise SystemExit(f"[FATAL] arch {arch} has {len(shas)} checkpoints {sorted(shas)}: pass --pin {arch}=<sha8>")
    recs = [r for r in recs if r["ckpt_sha8"] == pins[r["arch"]]]
    with open(os.path.join(a.out, "pins.json"), "w") as f: json.dump(pins, f, indent=2)

    M = ["RRA2", "RRA5", "RTA2", "RTA5", "RTA15", "AUC15", "AUC30", "n_pairs_R", "n_pairs_T", "ATE", "AbsRel", "d125"]
    write_csv(os.path.join(a.out, "rows.csv"),
              ["arch", "ckpt_sha8", "base_sha8", "data", "frames", "stride", "seed", "K", "train_K", "cond", "ratio", "depth_ratio", "row", "n_used", "tag", "eval_id"] + M,
              [[r["arch"], r["ckpt_sha8"], r["base_sha8"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["data"]["seed"], r["K"],
                r.get("train_K"), cond(r), r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"], r["data"]["n_used"], r["tag"], r.get("eval_id")]
               + [r["metrics"].get(m, float("nan")) for m in M] for r in recs])

    # [FIX] Do not silently overwrite experiments that share a display key.
    idx = {}
    for r in recs:
        table_key = (
            r["arch"],
            r["data"]["name"],
            r["data"]["frames"],
            r["data"]["stride"],
            r["K"],
            cond(r),
            r["prior"]["ratio"],
            r["prior"]["depth_ratio"],
            r["row"],
        )

        if table_key in idx:
            raise RuntimeError(
                f"Ambiguous table entry: {table_key}. "
                "Use a benchmark directory containing the intended "
                "checkpoint, seed and evaluation configuration only."
            )

        idx[table_key] = r["metrics"]

    def val(arch, c, met="RTA5", ratio=1.0, row="final", data=None, f=None, s=None, K=None, dr=0.0):
        m = idx.get((arch, data or a.data, f or a.frames, s or a.stride, K or a.K, c, 0.0 if c == "none" else ratio, dr, row))
        return m.get(met, float("nan")) if m else float("nan")

    def kappa(o, n, p):
        return (o - n) / (p - n) if all(np.isfinite([o, n, p])) and p - n > 1e-6 else float("nan")

    archs = sorted({r["arch"] for r in recs})
    conds = sorted({cond(r) for r in recs}, key=lambda c: (c.split("@")[0], float(c.split("@")[1]) if "noisy" in c else 0))
    pconds = [c for c in conds if c != "none"]

    # main table (mechanism table on --data / window / K; kappa is a descriptive quantity, no-regret is an empirical margin)
    hdr, rows = ["arch", "ckpt", "none@2", "none@5", "noneRRA@5", "noneAUC30"], []
    for c in pconds:
        hdr += [f"{c}@2", f"{c}@5", f"{c}:RRA5", f"{c}:AUC30", f"{c}:kappa5", f"{c}:kappaAUC30", f"{c}:noregret5", f"{c}:ATE"]
    for arch in archs:
        n2, n5, nr5, na = val(arch, "none", "RTA2"), val(arch, "none", "RTA5"), val(arch, "none", "RRA5"), val(arch, "none", "AUC30")
        row = [arch, pins[arch], f"{n2:.2f}", f"{n5:.2f}", f"{nr5:.2f}", f"{na:.2f}"]
        for c in pconds:
            o2, o5, orr, oa = val(arch, c, "RTA2"), val(arch, c, "RTA5"), val(arch, c, "RRA5"), val(arch, c, "AUC30")
            p5, pa = val(arch, c, "RTA5", row="prior"), val(arch, c, "AUC30", row="prior")
            nr = o5 - max(n5, p5) if np.isfinite(p5) and np.isfinite(n5) else float("nan")
            row += [f"{o2:.2f}", f"{o5:.2f}", f"{orr:.2f}", f"{oa:.2f}", f"{kappa(o5, n5, p5):.3f}", f"{kappa(oa, na, pa):.3f}", f"{nr:+.2f}", f"{val(arch, c, 'ATE'):.4f}"]
        rows.append(row)
    prior_row = ["prior (M*)", "--", "--", "--", "--", "--"]
    for c in pconds:
        src = next((ar for ar in archs if np.isfinite(val(ar, c, "RTA5", row="prior"))), archs[0])
        prior_row += [f"{val(src, c, 'RTA2', row='prior'):.2f}", f"{val(src, c, 'RTA5', row='prior'):.2f}", f"{val(src, c, 'RRA5', row='prior'):.2f}",
                      f"{val(src, c, 'AUC30', row='prior'):.2f}", "1.000", "1.000", "--", f"{val(src, c, 'ATE', row='prior'):.4f}"]
    write_csv(os.path.join(a.out, "main_table.csv"), hdr, [prior_row] + rows)
    with open(os.path.join(a.out, "main_table.tex"), "w") as f:
        esc = lambda x: str(x).replace("_", "\\_").replace("@", "@").replace("nan", "--")
        f.write("% auto-generated by eval/make_tables.py (protocol %s)\n\\begin{tabular}{@{}l%s@{}}\n\\toprule\n" % (a.protocol, "c" * (len(hdr) - 1)))
        f.write(" & ".join(esc(h) for h in hdr) + " \\\\\n\\midrule\n")
        for r in [prior_row] + rows: f.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    fin = [r for r in recs if r["row"] == "final"]
    write_csv(os.path.join(a.out, "regime.csv"), ["arch", "data", "frames", "stride", "K", "cond", "prior_RTA5", "none_RTA5", "out_RTA5", "out_RTA2", "kappa5", "kappaAUC30", "noregret5"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r),
                (p5 := val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])),
                (n5 := val(r["arch"], "none", "RTA5", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])),
                r["metrics"]["RTA5"], r["metrics"]["RTA2"], kappa(r["metrics"]["RTA5"], n5, p5),
                kappa(r["metrics"]["AUC30"], val(r["arch"], "none", "AUC30", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"]),
                      val(r["arch"], cond(r), "AUC30", row="prior", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])),
                r["metrics"]["RTA5"] - max(n5, p5) if np.isfinite(p5) and np.isfinite(n5) else float("nan")]
               for r in fin if r["prior"]["kind"] != "none" and r["prior"]["ratio"] == 1.0 and r["prior"]["depth_ratio"] == 0.0])
    write_csv(os.path.join(a.out, "coverage.csv"), ["arch", "data", "frames", "stride", "K", "cond", "ratio", "depth_ratio", "row", "RTA2", "RTA5", "RRA5", "AUC30", "n_pairs_T"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r), r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"],
                r["metrics"]["RTA2"], r["metrics"]["RTA5"], r["metrics"]["RRA5"], r["metrics"]["AUC30"], r["metrics"]["n_pairs_T"]]
               for r in recs if (r["row"].startswith("final") or r["row"].startswith("copy")) and r["prior"]["kind"] != "none"])
    write_csv(os.path.join(a.out, "iter.csv"), ["arch", "data", "frames", "stride", "K", "cond", "ratio", "depth_ratio", "iter", "RTA2", "RTA5", "RRA5", "AUC30"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r), r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"],
                r["metrics"]["RTA2"], r["metrics"]["RTA5"], r["metrics"]["RRA5"], r["metrics"]["AUC30"]] for r in recs if r["row"].startswith("IT")])
    write_csv(os.path.join(a.out, "ksweep.csv"), ["arch", "data", "frames", "stride", "cond", "K", "RTA2", "RTA5", "RRA5", "AUC30"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], cond(r), r["K"], r["metrics"]["RTA2"], r["metrics"]["RTA5"], r["metrics"]["RRA5"], r["metrics"]["AUC30"]]
               for r in fin if r["prior"]["ratio"] in (0.0, 1.0) and r["prior"]["depth_ratio"] == 0.0])
    write_csv(os.path.join(a.out, "perenv.csv"), ["arch", "env", "cond", "none_RTA5", "none_RRA5", "out_RTA5", "out_RRA5", "prior_RTA5", "kappa5", "n_pairs_T"],
              [[r["arch"], r["data"]["name"], cond(r), (n5 := val(r["arch"], "none", "RTA5", data=r["data"]["name"])), val(r["arch"], "none", "RRA5", data=r["data"]["name"]),
                r["metrics"]["RTA5"], r["metrics"]["RRA5"], (p5 := val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"])), kappa(r["metrics"]["RTA5"], n5, p5), r["metrics"]["n_pairs_T"]]
               for r in fin if r["data"]["name"].startswith("v2-") and r["prior"]["kind"] != "none"])
    write_csv(os.path.join(a.out, "stress.csv"), ["arch", "data", "frames", "stride", "cond", "RTA2", "RTA5", "RRA5", "prior_RTA5"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], cond(r), r["metrics"]["RTA2"], r["metrics"]["RTA5"], r["metrics"]["RRA5"],
                val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])]
               for r in fin if r["prior"]["ratio"] in (0.0, 1.0) and r["prior"]["depth_ratio"] == 0.0])

    envs = sorted({r["data"]["name"] for r in recs if r["data"]["name"].startswith("v2-")})
    ref = {e: v for e, v in ((e, val(a.ref_arch, "none", "RTA5", data=e)) for e in envs) if np.isfinite(v)}
    if len(ref) >= 2:
        med = float(np.median(list(ref.values()))); stratum = {e: ("vision-hard" if v < med else "vision-easy") for e, v in ref.items()}
        out = [["strata definition", f"{a.ref_arch} none RTA@5 median split = {med:.2f}", "", "", "", "", "", "", ""]]
        for arch in archs:
            for c in conds:
                for st in ("vision-hard", "vision-easy"):
                    sel = [m for m in ((idx.get((arch, e, a.frames, a.stride, a.K, c, 0.0 if c == "none" else 1.0, 0.0, "final")) or {}) for e in ref if stratum[e] == st)
                           if m and np.isfinite(m.get("RTA5", np.nan))]
                    if not sel: continue
                    # [FIX] Rotation and translation have different valid-pair counts.
                    w = np.array([m["n_pairs_T"] for m in sel], float)

                    pooled = {}
                    for metric in ("RTA2", "RTA5", "RRA5", "AUC30"):
                        count_key = (
                            "n_pairs_R" if metric.startswith("RRA")
                            else "n_pairs_T"
                        )
                        valid = [
                            m for m in sel
                            if np.isfinite(m[metric]) and m[count_key] > 0
                        ]
                        count = sum(m[count_key] for m in valid)
                        pooled[metric] = (
                            sum(m[metric] * m[count_key] for m in valid) / count
                            if count > 0 else float("nan")
                        )
                    out.append([arch, c, st, len(sel), int(w.sum()), f"{pooled['RTA2']:.2f}", f"{pooled['RTA5']:.2f}", f"{pooled['RRA5']:.2f}", f"{pooled['AUC30']:.2f}"])
        write_csv(os.path.join(a.out, "strata.csv"), ["arch", "cond", "stratum", "n_env", "n_pairs_T", "RTA2", "RTA5", "RRA5", "AUC30"], out)
    print("->", a.out, "| pins:", pins)


if __name__ == "__main__":
    main()