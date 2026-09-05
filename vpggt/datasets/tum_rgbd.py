#   TUM RGB-D (handheld). Offline prior: inertial_handheld @ 30 fps.
from vpggt.datasets.embodied import EmbodiedScenes, build_cache_or_viz


class TumRGBD(EmbodiedScenes):
    DATASET_LABEL = 'tum'


if __name__ == '__main__':
    build_cache_or_viz(TumRGBD, 'datasets/splits/tum_train',
                       'datasets/annotations/tum_train', z_far=10)