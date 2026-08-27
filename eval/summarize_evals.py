#!/usr/bin/env python3
"""Paper-ready summary of VPGGT mechanism evals.
Parses eval txt blocks; emits closure/capacity/corrosion CSVs and the
gamma-sweep figure. Usage: python eval/summarize_evals.py"""
import argparse, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["tag", "RRA2", "RRA5", "RRA15", "RTA2", "RTA5", "RTA15", "AUC30", "AbsRel", "d125"]

def parse(path):
    blocks, cur = [], None
    if not os.path.exists(path):
        return blocks
    for ln in open(path):
        if ln.startswith("prior="):
            cur = {"header": ln.strip(), "rows": {}}; blocks.append(cur); continue
        t = ln.split()
        if cur is not None and len(t) == len(COLS):
            try:
                cur["rows"][t[0]] = dict(zip(COLS[1:], map(float, t[1:])))
            except ValueError:
                pass
    return blocks

def h(hdr, key):
    m = re.search(re.escape(key) + r"([^\s,)]+)", hdr)
    return m.group(1) if m else ""

def cond(b):
    p = h(b["header"], "prior=")
    if p == "noisy": p += f"@{h(b['header'], 'level=')}"
    if p == "imu": p += f"@{h(b['header'], 'spec=')}"
    g = h(b["header"], "gate=(")
    anch = "anchor" if "anchor=v2" in b["header"] else "cond"
    return f"{p}|{anch}" + (f"|g={g}" if anch == "anchor" else "")

def final_row(b):
    tags = [t for t in b["rows"] if re.match(r"^\d", t)]
    return b["rows"][sorted(tags)[-1]] if tags else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--none", default="outputs/eval/sanity_none.txt")
    ap.add_argument("--e0", default="outputs/eval/E0_anatomy.txt")
    ap.add_argument("--e3", default="outputs/eval/E3_gate_sweep.txt")
    ap.add_argument("--out", default="outputs/eval/summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = final_row(parse(a.none)[0])                       # no-prior baseline
    lines = ["condition,RTA2,RTA5,AUC30,prior_RTA2,prior_RTA5,kappa2,kappa5,IT0_RTA5,IT3-IT1_RTA5"]
    sweeps = {}                                              # (prior-kind) -> [(gamma, RTA2, RTA5, prior2, prior5)]
    for b in parse(a.e0) + parse(a.e3):
        f, pr = final_row(b), b["rows"].get("prior")
        if f is None or pr is None: continue
        k2 = (f["RTA2"] - base["RTA2"]) / max(pr["RTA2"] - base["RTA2"], 1e-6)
        k5 = (f["RTA5"] - base["RTA5"]) / max(pr["RTA5"] - base["RTA5"], 1e-6)
        it0 = b["rows"].get("IT0", {}).get("RTA5", float("nan"))
        corr = (b["rows"].get("IT3", {}).get("RTA5", np.nan)
                - b["rows"].get("IT1", {}).get("RTA5", np.nan))
        lines.append(f"{cond(b)},{f['RTA2']:.2f},{f['RTA5']:.2f},{f['AUC30']:.2f},"
                     f"{pr['RTA2']:.2f},{pr['RTA5']:.2f},{k2:.3f},{k5:.3f},{it0:.2f},{corr:.2f}")
        g = h(b["header"], "gate=(")
        if g and "anchor=v2" in b["header"]:
            key = cond(b).split("|")[0]
            sweeps.setdefault(key, []).append(
                (float(g.split(",")[0]), f["RTA2"], f["RTA5"], pr["RTA2"], pr["RTA5"]))
    with open(os.path.join(a.out, "summary.csv"), "w") as fo:
        fo.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # gamma-sweep figure: net pull of the frozen refinement operator.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=150)
    for ax, met, mi in [(axes[0], "RTA@2", 1), (axes[1], "RTA@5", 2)]:
        for key, pts in sweeps.items():
            pts = sorted(pts)
            xs = [p[0] for p in pts]; ys = [p[mi] for p in pts]
            line, = ax.plot(xs, ys, marker="o", label=key)
            ax.axhline(pts[0][mi + 2], ls="--", lw=0.8, color=line.get_color(), alpha=0.6)
        ax.set_xlabel("gate  $\\gamma$  (0 = copy anchor, 1 = A1)")
        ax.set_ylabel(met); ax.legend(fontsize=7)
    fig.suptitle("Net pull of the frozen refinement operator on an anchored start")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "gamma_sweep.png"))
    print("->", a.out)

if __name__ == "__main__":
    main()