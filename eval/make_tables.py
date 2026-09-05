#!/usr/bin/env python3
"""The ONLY place tables are made. Reads every *.jsonl under --bench, dedupes by
row identity (last write wins), writes CSVs (+ a LaTeX main table).
[v3.1] adds strata.csv: V2 per-env rows pooled (pair-weighted, exact for threshold
metrics) into pre-registered vision-hard / vision-easy strata defined by the
REFERENCE architecture's no-prior RTA@5 (median split, parameter-free)."""
import argparse, csv, glob, json, os
from collections import OrderedDict
import numpy as np


def key(r):
    p, d = r["prior"], r["data"]
    return (r["arch"], r["ckpt_sha8"], d["name"], d["frames"], d["stride"], d["seed"], r["K"],
            p["kind"], p["profile"], p["level"], p["spec"], p["ratio"], p["depth_ratio"], r["row"])


def cond(r):
    p = r["prior"]
    return {"none": "none", "gt": "gt", "noisy": f"noisy@{p['level']:g}", "imu": f"imu@{p['spec']}"}[p["kind"]]


def load(bench):
    recs = OrderedDict()
    for f in sorted(glob.glob(os.path.join(bench, "**", "*.jsonl"), recursive=True)):
        for line in open(f):
            if line.strip():
                try:
                    r = json.loads(line); recs[key(r)] = r
                except json.JSONDecodeError:
                    pass
    return list(recs.values())


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="outputs/bench"); ap.add_argument("--out", default="outputs/bench/tables")
    ap.add_argument("--data", default="v2"); ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3); ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--ref_arch", default="omnivggt", help="architecture whose none-row defines the strata")   # [v3.1+]
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    recs = load(a.bench)
    if not recs:
        raise SystemExit("no records")
    M = ["RRA2", "RRA5", "RTA2", "RTA5", "RTA15", "AUC15", "AUC30", "ATE", "ATE_m", "scale_err", "AbsRel", "d125", "AbsRel_m"]

    # rows.csv — everything, flat
    write_csv(os.path.join(a.out, "rows.csv"),
              ["arch", "ckpt_sha8", "data", "frames", "stride", "K", "cond", "ratio", "depth_ratio", "row", "n_used", "tag", "scale_src"] + M,   # [v3.1~] +scale_src
              [[r["arch"], r["ckpt_sha8"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r),
                r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"], r["data"]["n_used"], r["tag"],
                json.dumps(r["metrics"].get("scale_src", {}))]                                                  # [v3.1+]
               + [r["metrics"].get(m, float("nan")) for m in M] for r in recs])

    idx = {(r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r),
            r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"]): r["metrics"] for r in recs}

    def val(arch, c, met="RTA5", ratio=1.0, row="final", data=None, f=None, s=None, K=None, dr=0.0):
        m = idx.get((arch, data or a.data, f or a.frames, s or a.stride, K or a.K, c,
                     0.0 if c == "none" else ratio, dr, row))
        return m.get(met, float("nan")) if m else float("nan")

    archs = sorted({r["arch"] for r in recs})
    conds = sorted({cond(r) for r in recs}, key=lambda c: (c.split("@")[0], float(c.split("@")[1]) if "noisy" in c else 0))

    # main table (mechanism table on --data / window / K)
    hdr, rows = ["arch", "none@2", "none@5", "noneRRA@5"], []                                                  # [v3.1~] +RRA
    for c in [c for c in conds if c != "none"]:
        hdr += [f"{c}@2", f"{c}@5", f"{c}:RRA5", f"{c}:kappa5", f"{c}:noregret5", f"{c}:sclErr", f"{c}:ATEm"]   # [v3.1~] +RRA5
    for arch in archs:
        n2, n5, nr5 = val(arch, "none", "RTA2"), val(arch, "none", "RTA5"), val(arch, "none", "RRA5")
        row = [arch, f"{n2:.2f}", f"{n5:.2f}", f"{nr5:.2f}"]
        for c in [c for c in conds if c != "none"]:
            o2, o5, orr = val(arch, c, "RTA2"), val(arch, c, "RTA5"), val(arch, c, "RRA5"); p5 = val(arch, c, "RTA5", row="prior")
            kap = (o5 - n5) / (p5 - n5) if np.isfinite(p5) and p5 - n5 > 1e-6 else float("nan")
            nr = o5 - max(n5, p5) if np.isfinite(p5) else float("nan")
            row += [f"{o2:.2f}", f"{o5:.2f}", f"{orr:.2f}", f"{kap:.3f}", f"{nr:+.2f}", f"{val(arch, c, 'scale_err'):.4f}", f"{val(arch, c, 'ATE_m'):.4f}"]
        rows.append(row)
    prior_row = ["prior (M*)", "--", "--", "--"]
    for c in [c for c in conds if c != "none"]:
        anyarch = archs[0]
        prior_row += [f"{val(anyarch, c, 'RTA2', row='prior'):.2f}", f"{val(anyarch, c, 'RTA5', row='prior'):.2f}",
                      f"{val(anyarch, c, 'RRA5', row='prior'):.2f}", "1.000", "--", "--", "--"]
    write_csv(os.path.join(a.out, "main_table.csv"), hdr, [prior_row] + rows)
    with open(os.path.join(a.out, "main_table.tex"), "w") as f:
        f.write("% auto-generated by eval/make_tables.py\n\\begin{tabular}{@{}l" + "c" * (len(hdr) - 1) + "@{}}\n\\toprule\n")
        f.write(" & ".join(h.replace("_", "\\_") for h in hdr) + " \\\\\n\\midrule\n")
        for r in [prior_row] + rows:
            f.write(" & ".join(str(x).replace("nan", "--") for x in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # regime.csv — output vs prior quality (the correct regime axis)
    write_csv(os.path.join(a.out, "regime.csv"), ["arch", "data", "frames", "stride", "K", "cond", "prior_RTA5", "none_RTA5", "out_RTA5", "out_RTA2", "kappa5", "noregret5"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r),
                (p5 := val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])),
                (n5 := val(r["arch"], "none", "RTA5", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])),
                r["metrics"]["RTA5"], r["metrics"]["RTA2"],
                (r["metrics"]["RTA5"] - n5) / (p5 - n5) if np.isfinite(p5) and np.isfinite(n5) and p5 - n5 > 1e-6 else float("nan"),
                r["metrics"]["RTA5"] - max(n5, p5) if np.isfinite(p5) and np.isfinite(n5) else float("nan")]
               for r in recs if r["row"] == "final" and r["prior"]["kind"] in ("noisy", "imu", "gt") and r["prior"]["ratio"] == 1.0])

    # coverage.csv (ratio sweep + AA/AU/UU), iter.csv (IT rows), ksweep.csv, perenv.csv, stress.csv
    write_csv(os.path.join(a.out, "coverage.csv"), ["arch", "data", "cond", "ratio", "row", "RTA2", "RTA5", "AUC30", "n_pairs"],
              [[r["arch"], r["data"]["name"], cond(r), r["prior"]["ratio"], r["row"], r["metrics"]["RTA2"], r["metrics"]["RTA5"],
                r["metrics"]["AUC30"], r["metrics"]["n_pairs"]] for r in recs if r["row"].startswith("final") and r["prior"]["kind"] != "none"])
    write_csv(os.path.join(a.out, "iter.csv"), ["arch", "data", "K", "cond", "ratio", "iter", "RTA2", "RTA5", "RRA5"],
              [[r["arch"], r["data"]["name"], r["K"], cond(r), r["prior"]["ratio"], r["row"], r["metrics"]["RTA2"], r["metrics"]["RTA5"],
                r["metrics"]["RRA5"]] for r in recs if r["row"].startswith("IT")])
    write_csv(os.path.join(a.out, "ksweep.csv"), ["arch", "data", "cond", "K", "RTA2", "RTA5"],
              [[r["arch"], r["data"]["name"], cond(r), r["K"], r["metrics"]["RTA2"], r["metrics"]["RTA5"]]
               for r in recs if r["row"] == "final" and r["prior"]["ratio"] in (0.0, 1.0)])
    write_csv(os.path.join(a.out, "perenv.csv"), ["arch", "env", "cond", "none_RTA5", "none_RRA5", "out_RTA5", "out_RRA5", "prior_RTA5", "kappa5", "n_pairs"],   # [v3.1~] +RRA, n_pairs
              [[r["arch"], r["data"]["name"], cond(r),
                (n5 := val(r["arch"], "none", "RTA5", data=r["data"]["name"])), val(r["arch"], "none", "RRA5", data=r["data"]["name"]),
                r["metrics"]["RTA5"], r["metrics"]["RRA5"],
                (p5 := val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"])),
                (r["metrics"]["RTA5"] - n5) / (p5 - n5) if np.isfinite(p5) and np.isfinite(n5) and p5 - n5 > 1e-6 else float("nan"),
                r["metrics"]["n_pairs"]]
               for r in recs if r["row"] == "final" and r["data"]["name"].startswith("v2-") and r["prior"]["kind"] != "none"])
    write_csv(os.path.join(a.out, "stress.csv"), ["arch", "data", "frames", "stride", "cond", "RTA2", "RTA5", "RRA5", "prior_RTA5"],
              [[r["arch"], r["data"]["name"], r["data"]["frames"], r["data"]["stride"], cond(r), r["metrics"]["RTA2"], r["metrics"]["RTA5"], r["metrics"]["RRA5"],
                val(r["arch"], cond(r), "RTA5", row="prior", data=r["data"]["name"], f=r["data"]["frames"], s=r["data"]["stride"], K=r["K"])]
               for r in recs if r["row"] == "final" and r["prior"]["ratio"] in (0.0, 1.0)])

    # ═══ [v3.1] begin: strata.csv — pre-registered vision-hard / vision-easy pooling of the V2 per-env rows ═══
    envs = sorted({r["data"]["name"] for r in recs if r["data"]["name"].startswith("v2-")})
    ref = {e: val(a.ref_arch, "none", "RTA5", data=e) for e in envs}
    ref = {e: v for e, v in ref.items() if np.isfinite(v)}
    if len(ref) >= 2:
        med = float(np.median(list(ref.values())))
        stratum = {e: ("vision-hard" if v < med else "vision-easy") for e, v in ref.items()}
        out = [["strata definition", f"{a.ref_arch} none RTA@5 median split = {med:.2f}", "", "", "", "", "", "", ""]]
        for arch in archs:
            for c in conds:
                for st in ("vision-hard", "vision-easy"):
                    es = [e for e in ref if stratum[e] == st]
                    sel = [(idx.get((arch, e, a.frames, a.stride, a.K, c, 0.0 if c == "none" else 1.0, 0.0, "final")) or {}) for e in es]
                    sel = [m for m in sel if m and np.isfinite(m.get("RTA5", np.nan))]
                    if not sel:
                        continue
                    w = np.array([m["n_pairs"] for m in sel], float)
                    pooled = {k: float((np.array([m[k] for m in sel]) * w).sum() / w.sum()) for k in ("RTA2", "RTA5", "RRA2", "RRA5", "AUC30")}
                    out.append([arch, c, st, len(sel), int(w.sum()), f"{pooled['RTA2']:.2f}", f"{pooled['RTA5']:.2f}", f"{pooled['RRA5']:.2f}", f"{pooled['AUC30']:.2f}"])
        write_csv(os.path.join(a.out, "strata.csv"), ["arch", "cond", "stratum", "n_env", "n_pairs", "RTA2", "RTA5", "RRA5", "AUC30"], out)
    # ═══ [v3.1] end ═══
    print("->", a.out)


if __name__ == "__main__":
    main()