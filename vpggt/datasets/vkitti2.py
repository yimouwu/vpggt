#   Virtual KITTI 2 (vehicular). Depth png uint16 cm. Offline prior: odometric_wheel @ 10 fps.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vpggt.datasets.embodied import EmbodiedScenes, build_cache_or_viz


class Vkitti2(EmbodiedScenes):
    DATASET_LABEL = 'vkitti2'
    SKY_THRESH = 650.0


if __name__ == '__main__':
    build_cache_or_viz(Vkitti2, 'datasets/splits/vkitti2_train',
                       'datasets/annotations/vkitti2_train', z_far=655)