import os, time, torch, torch.distributed as dist
lr = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr)                                  # BEFORE init: binds the PG device
try:    dist.init_process_group("nccl", device_id=torch.device(f"cuda:{lr}"))
except TypeError: dist.init_process_group("nccl")          # older torch
r, w = dist.get_rank(), dist.get_world_size()
if r == 0:
    print("[env]", {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL")}, flush=True)
    print("[ver] torch", torch.__version__, "cuda", torch.version.cuda,
          "nccl", torch.cuda.nccl.version(), "world", w, flush=True)

def probe(tag, mib, reps):
    x = torch.ones(mib * 1024 * 1024 // 4, device="cuda")
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(reps): dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.time() - t0) / reps
    got, want = x[0].item(), float(w) ** reps
    if r == 0:
        print(f"[{tag}] {mib:6d} MiB x{reps:<2d} {dt*1e3:9.2f} ms/op "
              f"busbw {2*(w-1)/w*(mib/1024)/dt:6.2f} GB/s  "
              f"{'OK' if abs(got-want) <= 1e-3*want else f'WRONG {got}!={want}'}", flush=True)
    del x; torch.cuda.empty_cache()

probe("A-single ", 4, 1)                    # exact replica of the ladder rung
probe("B-repeat ", 4, 5)                    # isolates back-to-back ops (not size)
for mib in (16, 25, 64, 128, 256, 1024):    # 25 MiB == DDP default bucket == the row that matters
    probe("C-ramp  ", mib, 3)
if r == 0: print("[done] all rungs survived", flush=True)
dist.destroy_process_group()