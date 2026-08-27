"""TartanAir V1 (train, uav_imu prior). First run builds the cache.
    python vpggt/datasets/tartanair_v1.py --build
    python vpggt/datasets/tartanair_v1.py --viz 100 --views 8
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.embodied import TarTanAirV1, build_cache_or_viz

if __name__ == "__main__":
    build_cache_or_viz(TarTanAirV1,
                       dataset_location='datasets/processed/tartanair',
                       annotation_dir='datasets/annotations/tartanair_v1',
                       z_far=1000)