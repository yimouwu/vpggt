#   TartanAir v1 (aerial, randomized motion). CUT3R-processed. Offline prior: inertial_consumer @ 10 fps.
#   build cache:  python vpggt/datasets/tartanair_v1.py --build [--root ... --ann ...]
#   visualize:    python vpggt/datasets/tartanair_v1.py --viz 100 --views 8
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vpggt.datasets.embodied import EmbodiedScenes, build_cache_or_viz


class TarTanAirV1(EmbodiedScenes):
    DATASET_LABEL = 'tartanair'
    SKY_THRESH = 1000.0


if __name__ == '__main__':
    build_cache_or_viz(TarTanAirV1, 'datasets/splits/tartanair_v1_train',
                       'datasets/annotations/tartanair_v1_train', z_far=1000)