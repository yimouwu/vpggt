"""TartanAir V2 (eval-only; real-IMU prior domain). Cache optional.
    python vpggt/datasets/tartanair_v2.py --build
    python vpggt/datasets/tartanair_v2.py --viz 100 --views 8
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vpggt.datasets.embodied import TarTanAirV2, build_cache_or_viz

if __name__ == "__main__":
    build_cache_or_viz(TarTanAirV2,
                       dataset_location='datasets/processed/tartanair_v2',
                       annotation_dir='datasets/annotations/tartanair_v2',
                       z_far=1000)