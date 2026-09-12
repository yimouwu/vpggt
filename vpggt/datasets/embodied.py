# --------------------------------------------------------
# Unified dataloader for the CUT3R-preprocessed embodied suite
# (TartanAir v1/v2, VKITTI2, TUM RGB-D, C3VD). One on-disk contract,
# one base class; per-platform subclasses live in their own files          # [v3.1~] was: thin per-platform subclasses + per-dataset runners.
# (tartanair_v1.py, tartanair_v2.py, vkitti2.py, tum_rgbd.py, c3vd.py).     # [v3.1+]
# --------------------------------------------------------
import os.path as osp
import cv2, os
import numpy as np
import sys
sys.path.append('.')
import torch
import glob
import json
import joblib
from PIL import Image

from vpggt.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from vpggt.datasets.base.base_stereo_view_dataset import is_good_type, view_name, transpose_to_landscape
from vpggt.utils.geometry import depth_to_world_coords_points, closed_form_inverse_se3
from vpggt.datasets.utils.image_ranking import compute_ranking
from vpggt.datasets.utils.misc import threshold_depth_map

np.random.seed(125)
torch.multiprocessing.set_sharing_strategy('file_system')


class EmbodiedScenes(BaseStereoViewDataset):
    """Every directory containing *_cam.npz is a scene:

        <scene>/{i:06d}_rgb.png|jpg     RGB
                {i:06d}_depth.npy|png   npy: meters | png: uint16 / DEPTH_PNG_SCALE
                {i:06d}_cam.npz         camera_pose (4x4 c2w), camera_intrinsics (3x3)
                [{i:06d}_imu.npz]       ignored here (TartanAir-V2; used by eval)
                [{i:06d}_mask.npy]      ignored (C3VD FOV mask == depth>0)

    include/exclude are substring filters on the scene path (train/eval
    splits). First run with use_cache=False walks the tree and writes the
    annotation cache into annotation_dir; training runs load it. Offline
    corrupted trajectories noisy_extrinsics_v{k}.joblib (from
    scripts/generate_noisy_priors.py) are picked up when present: per item
    the prior is clean GT w.p. prior_clean_prob, else one noisy version
    uniformly; a single version serves the whole multi-view item. Missing
    noisy files fall back to clean GT, so probes run before generation.

    [v3.1] Prior-source invariant (by construction, see _get_views): ONE source per
    item/window -- either clean GT on every frame or ONE noisy version on every
    frame. GT and noisy poses are never mixed inside a window; the model-side
    prior dropout (ZeroAggregator.select_camera_prior: 10% whole-window drop +
    prefix truncation) is applied independently on top of this choice.
    """
    DATASET_LABEL = 'embodied'
    DEPTH_PNG_SCALE = 100.0        # VKITTI2 stores uint16 centimeters
    SKY_THRESH = None              # e.g. 1000.0: depth >= thresh -> -1 (sky)
    FRAME_STRIDE = 1

    def __init__(self, dataset_location, annotation_dir,
                 use_cache=False, dset='', include=(), exclude=(),
                 z_far=100, top_k=64,
                 prior_noisy_versions=(1, 2, 3, 4), prior_clean_prob=0.2,
                 require_noisy_priors=False,
                 quick=False, verbose=False, *args, **kwargs):
        print(f'loading {self.DATASET_LABEL} dataset...')
        super().__init__(*args, **kwargs)
        self.dataset_label = self.DATASET_LABEL
        self.dataset_location = dataset_location
        self.annotation_dir = annotation_dir
        self.z_far = z_far
        self.top_k = top_k
        self.verbose = verbose
        self.prior_clean_prob = float(prior_clean_prob)
        if not 0.0 <= self.prior_clean_prob <= 1.0:
            raise ValueError("prior_clean_prob must lie in [0, 1]")
        self.require_noisy_priors = bool(require_noisy_priors)

        self.all_rgb_paths, self.all_depth_paths = [], []
        self.all_extrinsic, self.all_intrinsic = [], []
        self.full_idxs, self.seq_ranges = [], []
        self.rank = dict()
        self.noisy_extrinsics = {}

        if use_cache:
            d = annotation_dir
            self.all_rgb_paths = self._load_paths(osp.join(d, 'rgb_paths.json'))
            self.all_depth_paths = self._load_paths(osp.join(d, 'depth_paths.json'))
            self.full_idxs = list(range(len(self.all_rgb_paths)))
            self.rank = joblib.load(osp.join(d, 'rankings.joblib'))
            self.all_extrinsic = joblib.load(osp.join(d, 'extrinsics.joblib'))
            self.all_intrinsic = joblib.load(osp.join(d, 'intrinsics.joblib'))
            self.seq_ranges = joblib.load(osp.join(d, 'seq_ranges.joblib'))
            
            requested_versions = tuple(prior_noisy_versions)
            missing_noisy = []

            for v in requested_versions:
                f = osp.join(d, f'noisy_extrinsics_v{v}.joblib')
                if not osp.isfile(f):
                    missing_noisy.append(f)
                    continue

                values = joblib.load(f)
                poses = np.asarray(values)

                if poses.shape != (len(self.full_idxs), 4, 4):
                    raise ValueError(
                        f"Wrong noisy-prior shape: {f}: {poses.shape}"
                    )
                if not np.isfinite(poses).all():
                    raise ValueError(f"Non-finite noisy priors: {f}")

                self.noisy_extrinsics[v] = values

            if self.require_noisy_priors and self.prior_clean_prob < 1.0:
                if not requested_versions or missing_noisy:
                    raise FileNotFoundError(
                        "Required noisy priors are unavailable. "
                        f"requested={requested_versions}, missing={missing_noisy}"
                    )
                    
            print('found %d frames in %s (noisy versions: %s)'
                  % (len(self.full_idxs), d, sorted(self.noisy_extrinsics)))
            return

        scenes = self._find_scenes(dataset_location, include, exclude)
        if quick:
            scenes = scenes[:1]
        print('found %d scenes under %s' % (len(scenes), dataset_location))

        for seq in scenes:
            cams = sorted(glob.glob(osp.join(seq, '*_cam.npz')))[::self.FRAME_STRIDE]
            rgbs, deps, ok = [], [], True
            for c in cams:
                stem = c[:-len('_cam.npz')]
                rgb = stem + '_rgb.png'
                if not osp.exists(rgb):
                    rgb = stem + '_rgb.jpg'
                dep = stem + '_depth.npy'
                if not osp.exists(dep):
                    dep = stem + '_depth.png'
                if not (osp.exists(rgb) and osp.exists(dep)):
                    ok = False
                    break
                rgbs.append(rgb)
                deps.append(dep)
            if not ok or len(cams) < 24:
                print(f'skipping {seq} (incomplete or <24 frames)')
                continue

            s = len(self.full_idxs)
            self.full_idxs.extend(range(s, s + len(cams)))
            self.all_rgb_paths.extend(rgbs)
            self.all_depth_paths.extend(deps)

            extr_seq = []
            for c in cams:
                info = np.load(c)
                pose = np.array(info['camera_pose'], dtype=np.float32)
                K = np.array(info['camera_intrinsics'], dtype=np.float32)
                assert pose.shape == (4, 4) and K.shape == (3, 3), c
                self.all_extrinsic.append(pose)
                self.all_intrinsic.append(K)
                extr_seq.append(pose)

            ranking, _ = compute_ranking(np.array(extr_seq), lambda_t=1.0,
                                         normalize=True, batched=True)
            ranking = np.array(ranking, dtype=np.int64) + s
            for ind, i in enumerate(range(s, len(self.full_idxs))):
                self.rank[i] = ranking[ind]
            self.seq_ranges.append((s, len(self.full_idxs)))

        os.makedirs(annotation_dir, exist_ok=True)
        self._save_paths(self.all_rgb_paths, osp.join(annotation_dir, 'rgb_paths.json'))
        self._save_paths(self.all_depth_paths, osp.join(annotation_dir, 'depth_paths.json'))
        joblib.dump(self.all_extrinsic, osp.join(annotation_dir, 'extrinsics.joblib'))
        joblib.dump(self.all_intrinsic, osp.join(annotation_dir, 'intrinsics.joblib'))
        joblib.dump(self.rank, osp.join(annotation_dir, 'rankings.joblib'))
        joblib.dump(self.seq_ranges, osp.join(annotation_dir, 'seq_ranges.joblib'))
        print('cache written to %s (%d frames)' % (annotation_dir, len(self.full_idxs)))

    @staticmethod
    def _find_scenes(root, include, exclude):
        out = []
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):   # [v3.1~] was: os.walk(root)  (split dirs are symlinks)
            if any(f.endswith('_cam.npz') for f in filenames):
                keep = (not include or any(s in dirpath for s in include)) \
                       and not any(s in dirpath for s in exclude)
                if keep:
                    out.append(dirpath)
                dirnames[:] = []
        return sorted(out)

    @staticmethod
    def _load_paths(fname):
        with open(fname, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return [d[str(i)] for i in range(len(d))]

    @staticmethod
    def _save_paths(paths, fname):
        with open(fname, 'w') as f:
            json.dump({i: p for i, p in enumerate(paths)}, f, indent=4)

    def _read_depth(self, path):
        if path.endswith('.npy'):
            return np.load(path).astype(np.float32)
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        return d / self.DEPTH_PNG_SCALE

    def __len__(self):
        return len(self.full_idxs)

    def _get_views(self, index, num, resolution, rng):
        if num != 1:
            anchor = self.full_idxs[index]
            top_k = min(self.top_k, len(self.rank[anchor]))
            rest = self.rank[anchor][:top_k]
            full_idx = [anchor] + rng.choice(list(rest), size=num - 1, replace=True).tolist()
        else:
            full_idx = [self.full_idxs[index]]

        camera_pose_list = [self.all_extrinsic[i] for i in full_idx]
        # one prior SOURCE per item: clean GT (p = prior_clean_prob) or ONE noisy version for all frames   # [v3.1+] comment
        if self.noisy_extrinsics and rng.random() >= self.prior_clean_prob:
            vers = sorted(self.noisy_extrinsics.keys())
            v = vers[int(rng.integers(0, len(vers)))]
            prior_pose_list = [self.noisy_extrinsics[v][i] for i in full_idx]
        else:
            prior_pose_list = [p for p in camera_pose_list]

        views = []
        for n, i in enumerate(full_idx):
            impath = self.all_rgb_paths[i]
            rgb_image = Image.open(impath).convert('RGB')
            depthmap = self._read_depth(self.all_depth_paths[i])
            if self.SKY_THRESH is not None:
                depthmap[depthmap >= self.SKY_THRESH] = -1.0
            depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)
            depthmap = threshold_depth_map(depthmap, max_percentile=98,
                                           min_percentile=-1)
            intrinsic = self.all_intrinsic[i]
            rgb_image, depthmap, intrinsic = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsic, resolution, rng=rng, info=impath)

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                camera_pose=camera_pose_list[n],
                camera_pose_prior=np.asarray(prior_pose_list[n], dtype=np.float32),
                camera_intrinsics=intrinsic,
                dataset=self.dataset_label,
                label=osp.relpath(osp.dirname(impath), self.dataset_location).replace('/', '_'),
                instance=osp.split(impath)[1],
            ))
        return views

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx, ar_idx, *rest = idx
            num = rest[0] if rest else 1
        else:
            assert len(self._resolutions) == 1
            ar_idx, num = 0, 1

        if self.seed:
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, '_rng'):
            self._rng = np.random.default_rng(seed=torch.initial_seed())

        resolution = self._resolutions[ar_idx]
        views = self._get_views(idx, num, resolution, self._rng)
        assert len(views) == num

        for v, view in enumerate(views):
            assert 'pts3d' not in view and 'valid_mask' not in view
            view['idx'] = (idx, ar_idx, v)
            width, height = view['img'].size
            view['true_shape'] = np.int32((height, width))
            view['img'] = self.transform(view['img'])
            assert np.isfinite(view['camera_pose']).all(), view_name(view)
            assert np.isfinite(view['depthmap']).all(), view_name(view)
            view['z_far'] = np.float32(self.z_far) # view['z_far'] = self.z_far
            for key, val in view.items():
                res, err = is_good_type(key, val)
                assert res, f"{err} with {key}={val}"
            view['camera_pose'] = closed_form_inverse_se3(view['camera_pose'][None])[0]
            view['camera_pose_prior'] = closed_form_inverse_se3(view['camera_pose_prior'][None])[0]
            w, c, m = depth_to_world_coords_points(view['depthmap'],
                                                   view['camera_pose'],
                                                   view['camera_intrinsics'],
                                                   z_far=self.z_far)
            view['world_coords_points'] = w
            view['cam_coords_points'] = c
            view['point_mask'] = m

        for view in views:
            transpose_to_landscape(view)
            view['rng'] = int.from_bytes(self._rng.bytes(4), 'big')

        field_config = {
            'img': ('images', torch.stack),
            'depthmap': ('depth', lambda x: np.stack([d[:, :, np.newaxis] for d in x])),
            'camera_pose': ('extrinsic', lambda x: np.stack([p[:3] for p in x])),
            'camera_pose_prior': ('extrinsic_prior', lambda x: np.stack([p[:3] for p in x])),
            'camera_intrinsics': ('intrinsic', np.stack),
            'world_coords_points': ('world_points', np.stack),
            'true_shape': ('true_shape', np.array),
            'point_mask': ('valid_mask', np.stack),
            'label': ('label', lambda x: x),
            'instance': ('instance', lambda x: x),
        }
        result = {}
        for fk, (ok_, fn) in field_config.items():
            result[ok_] = fn([view[fk] for view in views])
        result['dataset'] = self.dataset_label
        return result


# [v3.1] subclasses moved to per-dataset modules (OmniVGGT convention):
#   tartanair_v1.py, tartanair_v2.py, vkitti2.py, tum_rgbd.py, c3vd.py


# ---------------- per-dataset runner helpers (README-style first run) ------

def visualize_item(views, num_views, out):
    from vpggt.viz import SceneViz, auto_cam_size
    from vpggt.utils.image import rgb
    viz = SceneViz()
    poses = views['extrinsic']
    c2w = closed_form_inverse_se3(poses)
    cam_size = max(auto_cam_size(poses), 0.25)
    for i in range(num_views):
        colors = rgb(views['images'][i])
        viz.add_pointcloud(views['world_points'][i], colors, views['valid_mask'][i])
        viz.add_camera(pose_c2w=c2w[i], focal=views['intrinsic'][i][0, 0],
                       color=(255, 0, 0), image=colors, cam_size=cam_size)
    viz.save_glb(out)
    print('saved', out)


def build_cache_or_viz(cls, dataset_location, annotation_dir, z_far,
                       include=(), exclude=()):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true', help='first run: build the cache')
    ap.add_argument('--viz', type=int, default=None, help='item index to visualize')
    ap.add_argument('--views', type=int, default=8)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--root', default=dataset_location, help='dataset location (default: module constant)')   # [v3.1+]
    ap.add_argument('--ann', default=annotation_dir, help='annotation cache dir (default: module constant)')   # [v3.1+]
    a = ap.parse_args()
    common = dict(dataset_location=a.root, annotation_dir=a.ann,                                          # [v3.1~] was: dataset_location=dataset_location, annotation_dir=annotation_dir,
                  z_far=z_far, include=include, exclude=exclude,
                  resolution=(518, 378), aug_crop=16, seed=985, top_k=64)
    if a.build:
        cls(use_cache=False, quick=a.quick, **common)
        return
    ds = cls(use_cache=True, **common)
    idx = a.viz if a.viz is not None else 0
    views = ds[(idx, 0, a.views)]
    print({k: (tuple(v.shape) if hasattr(v, 'shape') else type(v).__name__)
           for k, v in views.items()})
    if a.viz is not None:
        visualize_item(views, a.views, f"{cls.DATASET_LABEL}_scene{idx}.glb")