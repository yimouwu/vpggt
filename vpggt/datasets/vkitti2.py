"""VKITTI2 (train split: Scene01/02/06/18 x clone/morning/fog; av_wheel prior).
    python vpggt/datasets/vkitti2.py --build
    python vpggt/datasets/vkitti2.py --viz 100 --views 8
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.embodied import Vkitti2, build_cache_or_viz

if __name__ == "__main__":
    build_cache_or_viz(Vkitti2,
                       dataset_location='datasets/processed/processed_vkitti',
                       annotation_dir='datasets/annotations/vkitti2_train',
                       z_far=655,
                       exclude=('Scene20', '15-deg-left', 'overcast', 'rain', 'sunset'))