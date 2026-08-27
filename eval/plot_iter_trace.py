#!/usr/bin/env python3
"""Iteration-convergence figure: RTA across IT0..IT3 per eval block, with each
block's prior row as a dashed reference. Legend now includes the ratio tag."""
import argparse, os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["tag", "RRA2", "RRA5", "RRA15", "RTA2", "RTA5", "RTA15", "AUC30", "AbsRel", "d125"]

def parse_blocks(path):
    blocks, cur = [], None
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

def short_label(header, rows):
    lab = []
    for key in ("prior=", "level=", "spec=", "gate=("):
        m = re.search(re.escape(key) + r"([^\s,)]+)", header)
        if m:
            lab.append(key.rstrip("=(") + ":" + m.group(1))
    tags = sorted(t for t in rows if re.match(r"^\d", t))
    if tags:
        lab.append("r:" + tags[-1])
    return " ".join(lab)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", required=True)
    ap.add_argument("--metric", default="RTA5", choices=["RTA5", "RTA2", "RRA5", "AUC30"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    blocks = [b for b in parse_blocks(a.txt) if any(k.startswith("IT") for k in b["rows"])]
    if not blocks:
        print("no IT rows found; run eval with --dump_iters"); return
    seen = set()   # skip exact duplicate blocks (append-mode reruns)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=150)
    for b in blocks:
        key = b["header"] + str(sorted(b["rows"].items()))
        if key in seen:
            continue
        seen.add(key)
        its = sorted(k for k in b["rows"] if k.startswith("IT"))
        y = [b["rows"][k][a.metric] for k in its]
        line, = ax.plot(range(len(its)), y, marker="o", label=short_label(b["header"], b["rows"]))
        if "prior" in b["rows"]:
            ax.axhline(b["rows"]["prior"][a.metric], ls="--", lw=0.7,
                       color=line.get_color(), alpha=0.5)
    ax.set_xlabel("refinement iteration"); ax.set_ylabel(a.metric)
    ax.set_xticks(range(4)); ax.set_xticklabels(["IT0", "IT1", "IT2", "IT3"])
    ax.legend(fontsize=6); fig.tight_layout()
    out = a.out or a.txt.replace(".txt", f"_{a.metric}_trace.png")
    fig.savefig(out); print("->", out)

if __name__ == "__main__":
    main()