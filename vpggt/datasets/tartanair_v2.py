#   TartanAir-V2 (EVAL ONLY; never trained on). Prior comes from the shipped IMU (imu_dr.py).
from vpggt.datasets.embodied import EmbodiedScenes, build_cache_or_viz


class TarTanAirV2(EmbodiedScenes):
    DATASET_LABEL = 'tartanair_v2'
    SKY_THRESH = 1000.0


if __name__ == '__main__':
    build_cache_or_viz(TarTanAirV2, 'datasets/processed/tartanair_v2',
                       'datasets/annotations/tartanair_v2', z_far=1000)