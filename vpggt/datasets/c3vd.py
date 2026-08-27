"""C3VD (train split: all but three held-out sequences; em_iid prior).
Adjust `exclude` to real held-out names after `ls datasets/processed/c3vd`.
    python vpggt/datasets/c3vd.py --build
    python vpggt/datasets/c3vd.py --viz 50 --views 8
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.embodied import C3VD, build_cache_or_viz

if __name__ == "__main__":
    build_cache_or_viz(C3VD,
                       dataset_location='datasets/processed/c3vd',
                       annotation_dir='datasets/annotations/c3vd_train',
                       z_far=0.20,
                       include=('_a',),
                       exclude=('sigmoid_t2_a', 'desc_t4_a'))