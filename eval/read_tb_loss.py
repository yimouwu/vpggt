"""Extract specific scalar values (e.g. train/loss_T at step 0 and last) from
TensorBoard event files. Handles multiple event files in one directory."""
import argparse
import glob
import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def dump_tag(logdir: str, tag: str) -> None:
    """Print step→value for one scalar tag across all event files in logdir."""
    for ev in sorted(glob.glob(os.path.join(logdir, "events.out.tfevents.*"))):
        acc = EventAccumulator(ev, size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags().get("scalars", [])
        if tag not in tags:
            continue
        events = acc.Scalars(tag)
        print(f"\n=== {os.path.basename(ev)} ===")
        print(f"tag='{tag}'  n_points={len(events)}")
        print(f"  step {events[0].step:>4}: {events[0].value:.6f}   (first)")
        print(f"  step {events[-1].step:>4}: {events[-1].value:.6f}   (last)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="outputs/smoke-prc/tensorboard")
    ap.add_argument("--tag", default="train/loss_T")
    ap.add_argument("--list", action="store_true", help="list all available tags")
    args = ap.parse_args()

    if args.list:
        for ev in sorted(glob.glob(os.path.join(args.logdir, "events.out.tfevents.*"))):
            acc = EventAccumulator(ev); acc.Reload()
            print(f"\n{os.path.basename(ev)}:")
            for t in acc.Tags().get("scalars", []):
                print(f"   {t}")
        return

    dump_tag(args.logdir, args.tag)


if __name__ == "__main__":
    main()
    
    
# python eval/read_tb_loss.py --list

# return:
# events.out.tfevents.1786263071.autodl-container-e4034a842c-9fb9ab65.13843.0:
#    train/loss_camera
#    train/loss_T
#    train/loss_R
#    train/loss_FL
#    train/objective
#    lr/group_0
#    train/epoch

# events.out.tfevents.1786267948.autodl-container-e4034a842c-9fb9ab65.48983.0:

# events.out.tfevents.1786268890.autodl-container-e4034a842c-9fb9ab65.52099.0:

# events.out.tfevents.1786269084.autodl-container-e4034a842c-9fb9ab65.53412.0: