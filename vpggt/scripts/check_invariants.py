#!/usr/bin/env python3
"""[v3.4] PRC invariants on the released OmniVGGT weights (no training). Internal checks:
 (1) PRC on + no prior == PRC off, all iterations bitwise;  (2) full prior: IT0 bitwise equal (anchor acts after IT0);
 (3) full prior: final output differs (expected on real data; printed, not asserted);  (4) partial prior [0..2]: IT0 equal;
 (5) K=2 -> exactly 2 outputs.  With --upstream /path/to/OmniVGGT-official the PRC-off model is compared to the OFFICIAL
 implementation (max |diff| over all iterations; bitwise reported)."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from eval.eval_prior_pose import BASE, load_scene, prep_images
from vpggt.models.vpggt import VPGGT
from vpggt.utils.geometry import closed_form_inverse_se3
from safetensors.torch import load_file

ap = argparse.ArgumentParser(); ap.add_argument("--scene", required=True); ap.add_argument("--frames", type=int, default=6)
ap.add_argument("--upstream", default=None, help="path of OmniVGGT-official (adds it to sys.path)"); a = ap.parse_args()
dev = "cuda"; sd = load_file(BASE)
models = {p: VPGGT(enable_point=False, use_prior_init=p, enable_checkpoint=False).to(dev).eval() for p in (False, True)}
for m in models.values():
    miss, unexp = m.load_state_dict(sd, strict=False); assert not miss and all(k.startswith("point_head.") for k in unexp), (miss, unexp)
frames, c2w, K, _ = load_scene(a.scene); idx = np.arange(a.frames) * 3
ims, sc = prep_images([frames[i][0] for i in idx]); _, _, H, W = ims.shape; Ks = K[idx].copy()
for k, (sx, sy) in enumerate(sc): Ks[k, 0] *= sx; Ks[k, 1] *= sy
kw = dict(images=ims[None].to(dev), extrinsics=torch.from_numpy(closed_form_inverse_se3(c2w[idx])[:, :3][None]).float().to(dev),
          intrinsics=torch.from_numpy(Ks[None]).float().to(dev), depth=torch.zeros(1, a.frames, H, W, 1, device=dev),
          mask=torch.zeros(1, a.frames, H, W, device=dev), depth_prior_index=[])
with torch.no_grad():
    o0 = {p: m.inference(camera_prior_index=[], **kw)["pose_enc_list"] for p, m in models.items()}
    o1 = {p: m.inference(camera_prior_index=list(range(a.frames)), **kw)["pose_enc_list"] for p, m in models.items()}
    o2 = {p: m.inference(camera_prior_index=[0, 1, 2], **kw)["pose_enc_list"] for p, m in models.items()}
    k2 = models[True].inference(camera_prior_index=list(range(a.frames)), num_iterations=2, **kw)["pose_enc_list"]
assert all(torch.equal(x, y) for x, y in zip(o0[False], o0[True])), "FAIL (1): PRC on + no prior != PRC off"
assert torch.equal(o1[False][0], o1[True][0]), "FAIL (2): IT0 differs under a full prior"
assert torch.equal(o2[False][0], o2[True][0]), "FAIL (4): IT0 differs under a partial prior"
assert len(k2) == 2, "FAIL (5): K=2 did not yield 2 outputs"
d3 = (o1[True][-1] - o1[False][-1]).abs().mean().item()
gs, t0 = models[True].camera_head.last_gauge_s, models[True].camera_head.last_t0_norm
print(f"OK (1)(2)(4)(5). (3) |IT{len(o1[True])-1} delta| PRC vs off = {d3:.5f} ({'differs' if d3 > 0 else 'IDENTICAL - unexpected on real data'})")
print(f"gauge_s={gs.flatten().tolist()}  IT0 |t_0|={t0.tolist()}")
if a.upstream:
    sys.path.insert(0, a.upstream)
    from omnivggt.models.omnivggt import OmniVGGT                       # official implementation
    up = OmniVGGT().to(dev).eval(); up.load_state_dict(sd, strict=False)
    with torch.no_grad():
        for name, ci in (("no prior", []), ("full prior", list(range(a.frames)))):
            ref = up.inference(images=kw["images"], extrinsics=kw["extrinsics"], intrinsics=kw["intrinsics"], depth=kw["depth"],
                               mask=kw["mask"], depth_gt_index=[], camera_gt_index=ci)["pose_enc_list"]
            ours = models[False].inference(camera_prior_index=ci, **kw)["pose_enc_list"]
            md = max((x - y).abs().max().item() for x, y in zip(ref, ours)); bit = all(torch.equal(x, y) for x, y in zip(ref, ours))
            print(f"upstream check [{name}]: max|diff|={md:.2e} bitwise={bit}"); assert md < 1e-4, "FAIL: VPGGT(PRC off) != official OmniVGGT"