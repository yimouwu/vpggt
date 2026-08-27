#!/usr/bin/env python3
"""Per-split closure ratio: parse v2_split_{gt,none}.txt, compute kappa_T@{2,5}
per ENV/DIFficulty, scatter kappa vs no-prior visual ability. Easy=circle,
Hard=triangle, same environment connected. Also writes a CSV."""
import argparse, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["ratio","RRA2","RRA5","RRA15","RTA2","RTA5","RTA15","AUC30","AbsRel","d125"]

def parse(path, row_tag):
    out = {}
    key = None
    for ln in open(path):
        m = re.search(r"data=\S*tartanair_v2/([^/\s]+)/(Easy|Hard)", ln)
        if m: key = (m.group(1), m.group(2)); continue
        t = ln.split()
        if key and len(t) == len(COLS) and t[0] == row_tag:
            out[key] = dict(zip(COLS[1:], map(float, t[1:])))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt",   default="outputs/eval/v2_split_gt.txt")
    ap.add_argument("--none", default="outputs/eval/v2_split_none.txt")
    ap.add_argument("--out",  default="outputs/figures/kappa_split")
    a = ap.parse_args()
    G, N = parse(a.gt, "1.00"), parse(a.none, "0.00")
    rows = []
    for k in sorted(set(G) & set(N)):
        k5 = (G[k]["RTA5"] - N[k]["RTA5"]) / max(100 - N[k]["RTA5"], 1e-6)
        k2 = (G[k]["RTA2"] - N[k]["RTA2"]) / max(100 - N[k]["RTA2"], 1e-6)
        rows.append((k[0], k[1], N[k]["RTA5"], k5, k2))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "kappa_split.csv"), "w") as f:
        f.write("env,diff,none_RTA5,kappaT5,kappaT2\n")
        for r in rows: f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.3f},{r[4]:.3f}\n")
    for tag, ki in [("kappaT5", 3), ("kappaT2", 4)]:
        fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=150)
        envs = sorted(set(r[0] for r in rows))
        for e in envs:
            pts = {r[1]: (r[2], r[ki]) for r in rows if r[0] == e}
            if "Easy" in pts and "Hard" in pts:
                ax.plot([pts["Easy"][0], pts["Hard"][0]],
                        [pts["Easy"][1], pts["Hard"][1]], c="gray", lw=0.7, alpha=0.6, zorder=1)
            for d, mk in [("Easy", "o"), ("Hard", "^")]:
                if d in pts:
                    ax.scatter(*pts[d], marker=mk, s=45, zorder=2, label=None)
                    ax.annotate(e, pts[d], fontsize=5, alpha=0.65)
        ax.scatter([], [], marker="o", c="k", label="Easy")
        ax.scatter([], [], marker="^", c="k", label="Hard")
        ax.set_xlabel("no-prior RTA@5 (visual ability)"); ax.set_ylabel(tag)
        ax.axhline(1.0, ls="--", c="k", lw=0.6); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"{tag}.png"))
    print("->", a.out)

if __name__ == "__main__":
    main()