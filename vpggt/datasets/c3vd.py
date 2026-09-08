#   C3VD (endoscopic). FOV mask == depth>0. Offline prior: em_tracker (i.i.d., idealized) @ 30 fps.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vpggt.datasets.embodied import EmbodiedScenes, build_cache_or_viz


class C3VD(EmbodiedScenes):
    DATASET_LABEL = 'c3vd'
    FRAME_STRIDE = 1


if __name__ == '__main__':
    build_cache_or_viz(C3VD, 'datasets/splits/c3vd_train',
                       'datasets/annotations/c3vd_train', z_far=0.15)