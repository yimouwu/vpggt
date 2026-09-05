#!/usr/bin/env bash
# [v3.1+] Scene inventory of the processed domains: leaf dir, #frames, size. Paste outputs/inventory.txt back.
set -uo pipefail; cd "$(dirname "$0")/../.."
for R in datasets/processed/tartanair datasets/processed/processed_vkitti datasets/processed/tum datasets/processed/c3vd datasets/processed/tartanair_v2; do
  [ -d "$R" ] || { echo "== $R  (absent)"; continue; }
  echo "== $R  $(du -sh "$R" 2>/dev/null | cut -f1)"
  find "$R" -type d | sort | while read -r d; do
    n=$(ls "$d"/*_cam.npz 2>/dev/null | wc -l); [ "$n" -gt 0 ] && printf "  %-70s %6d frames\n" "${d#$R/}" "$n"
  done
done