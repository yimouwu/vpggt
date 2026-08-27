"""Plot training loss curves from TensorBoard event files.

Auto-selects the event file with the MOST data points (the longest run),
or use --event to pick one explicitly.

Usage:
    python eval/plot_tb_loss.py \
        --logdir outputs/probe-prior-residual-connection/tensorboard \
        --out outputs/figures/probe_c_loss.png
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Loss tags to plot (one subplot each)
LOSS_TAGS = ["train/objective", "train/loss_camera",
             "train/loss_T", "train/loss_R", "train/loss_FL"]


def load_accumulator(ev_path: str) -> EventAccumulator:
    acc = EventAccumulator(ev_path, size_guidance={"scalars": 0})
    acc.Reload()
    return acc


def pick_longest_event(logdir: str, probe_tag: str = "train/objective") -> str:
    """Return the event file containing the most points for probe_tag."""
    best, best_n = None, -1
    for ev in glob.glob(os.path.join(logdir, "events.out.tfevents.*")):
        acc = load_accumulator(ev)
        if probe_tag not in acc.Tags().get("scalars", []):
            continue
        n = len(acc.Scalars(probe_tag))
        if n > best_n:
            best, best_n = ev, n
    if best is None:
        raise ValueError(f"No event file with tag '{probe_tag}' in {logdir}")
    print(f"[selected] {os.path.basename(best)}  ({best_n} points)")
    return best


def plot_losses(ev_path: str, out_path: str, smooth: int = 0) -> None:
    """Draw one subplot per loss tag; optional running-mean smoothing."""
    acc = load_accumulator(ev_path)
    available = acc.Tags().get("scalars", [])
    tags = [t for t in LOSS_TAGS if t in available]

    n = len(tags)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, tag in zip(axes, tags):
        ev = acc.Scalars(tag)
        steps = [e.step for e in ev]
        vals = [e.value for e in ev]

        ax.plot(steps, vals, lw=0.6, alpha=0.4, color="tab:blue", label="raw")
        if smooth > 1 and len(vals) > smooth:
            sm = _running_mean(vals, smooth)
            ax.plot(steps[smooth - 1:], sm, lw=1.8, color="tab:red",
                    label=f"MA({smooth})")
        ax.set_title(f"{tag}\nfirst={vals[0]:.4f}  last={vals[-1]:.4f}",
                     fontsize=10)
        ax.set_xlabel("step")
        ax.set_yscale("log")               # loss usually spans decades
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[saved] {out_path}")
    plt.close()


def _running_mean(x: list[float], w: int) -> list[float]:
    """Simple moving average of window w."""
    import numpy as np
    return list(np.convolve(x, np.ones(w) / w, mode="valid"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir",
                    default="outputs/probe-prior-residual-connection/tensorboard")
    ap.add_argument("--out", default="outputs/figures/probe_c_loss.png")
    ap.add_argument("--event", default=None,
                    help="explicit event file; default = longest run")
    ap.add_argument("--smooth", type=int, default=50,
                    help="moving-average window (0 = off)")
    args = ap.parse_args()

    ev = args.event or pick_longest_event(args.logdir)
    plot_losses(ev, args.out, smooth=args.smooth)


if __name__ == "__main__":
    main()