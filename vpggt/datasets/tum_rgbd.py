"""TUM RGB-D (train split: halfsphere sequences; handheld_imu prior).
    python vpggt/datasets/tum_rgbd.py --build
    python vpggt/datasets/tum_rgbd.py --viz 50 --views 8
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.embodied import TumRGBD, build_cache_or_viz

if __name__ == "__main__":
    build_cache_or_viz(TumRGBD,
                       dataset_location='datasets/processed/tum',
                       annotation_dir='datasets/annotations/tum_train',
                       z_far=10,
                       include=('halfsphere',))