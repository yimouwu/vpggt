"""Associate RGB and depth frames by timestamp (TUM RGB-D benchmark tool)."""

import argparse


def read_file_list(filename: str) -> dict[float, list[str]]:
    """Read a TUM-format timestamp file → {timestamp: [col1, col2, ...]}."""
    result = {}
    with open(filename) as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                result[float(parts[0])] = parts[1:]
    return result


def associate(
    first_list: dict, second_list: dict,
    offset: float = 0.0, max_difference: float = 0.02,
) -> list[tuple[float, float]]:
    """Match timestamps from two lists within max_difference (seconds)."""
    first_keys  = sorted(first_list.keys())
    second_keys = sorted(second_list.keys())

    matches = []
    second_idx = 0
    for a_ts in first_keys:
        best, best_diff = None, max_difference
        for b_ts in second_keys:
            diff = abs(a_ts - b_ts - offset)
            if diff < best_diff:
                best = b_ts
                best_diff = diff
        if best is not None:
            matches.append((a_ts, best))
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Associate two TUM timestamp files")
    parser.add_argument("first_file")
    parser.add_argument("second_file")
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--max_difference", type=float, default=0.02)
    args = parser.parse_args()

    first  = read_file_list(args.first_file)
    second = read_file_list(args.second_file)
    matches = associate(first, second, args.offset, args.max_difference)

    for a, b in matches:
        print(f"{a:.6f} {' '.join(first[a])} {b:.6f} {' '.join(second[b])}")