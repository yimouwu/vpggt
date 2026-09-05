#!/usr/bin/env bash
# Filesystem-level train/test splits: symlink each leaf scene dir (holding *_cam.npz)
# into datasets/splits/<name>_{train,test}. Then rebuild annotation caches from the
# TRAIN split and regenerate noisy priors. Fill TEST_* from outputs/inventory.txt (paths relative to root).
set -euo pipefail; cd "$(dirname "$0")/../.."
declare -A ROOT=([tartanair_v1]=datasets/processed/tartanair [vkitti2]=datasets/processed/processed_vkitti
                 [tum]=datasets/processed/tum [c3vd]=datasets/processed/c3vd)
# ── held-out scene lists (relative to ROOT). VERIFY against inventory.txt before running.
TEST_tartanair_v1=( )                      # e.g. abandonedfactory/Easy/P000 abandonedfactory/Hard/P000 ...  (1 traj per env x difficulty)
TEST_vkitti2=( )                           # e.g. Scene20/*  and unseen weather dirs
TEST_tum=( )                               # e.g. the two held-out sequences
TEST_c3vd=( )                              # e.g. *_t4_* (unseen texture) and *_t[123]_b (unseen video)
split_one() { local name=$1 root=$2; shift 2; local tests=("$@")
  local tr=datasets/splits/${name}_train te=datasets/splits/${name}_test; rm -rf $tr $te; mkdir -p $tr $te
  while IFS= read -r leaf; do rel=${leaf#$root/}; dst=$tr
    for t in "${tests[@]}"; do [[ "$rel" == $t* ]] && dst=$te; done
    mkdir -p "$dst/$(dirname $rel)"; ln -s "$(realpath $leaf)" "$dst/$rel"
  done < <(find $root -type d -exec sh -c 'ls "$1"/*_cam.npz >/dev/null 2>&1' _ {} \; -print | sort)
  echo "$name: train=$(find $tr -type l | wc -l) test=$(find $te -type l | wc -l)"; }
split_one tartanair_v1 ${ROOT[tartanair_v1]} "${TEST_tartanair_v1[@]}"
split_one vkitti2      ${ROOT[vkitti2]}      "${TEST_vkitti2[@]}"
split_one tum          ${ROOT[tum]}          "${TEST_tum[@]}"
split_one c3vd         ${ROOT[c3vd]}         "${TEST_c3vd[@]}"
# ── rebuild TRAIN annotation caches (per-dataset modules) and noisy priors
python vpggt/datasets/tartanair_v1.py --build      # [v3.1~] was: inline python importing from vpggt.datasets.embodied
python vpggt/datasets/vkitti2.py --build
python vpggt/datasets/tum_rgbd.py --build
python vpggt/datasets/c3vd.py --build
python vpggt/scripts/generate_noisy_priors.py --n_versions 5 --overwrite