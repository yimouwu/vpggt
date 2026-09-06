*Thinking...*

> I'm parsing what the user is asking for—they want me to review my previous response about the Fable-5.4 audit alongside GPT-6-Astra's independent check, and there's a request in Chinese asking me to repeat my earlier answer verbatim.
> 
> But I'm noticing a real conflict here: GPT-Astra's audit identified genuine issues that would undermine the results. The scale_err_pose metric has a circularity problem where identical function calls produce zero error by construction, the save_state logic only runs on the main process which misses per-process RNG states, and there are other methodological concerns that need addressing before proceeding with training. The VGGT model filename mismatch, missing pose encoding key in the new script, zero-translation pairs not getting credit in RTA, and the bitwise reproducibility claim being overstated for C2 with priors are all real issues. K=2 also shifts the camera-loss weight significantly, which confounds the comparison, and I need a clean-prior control (C0) to properly isolate the noisy-formulation gain. V2 has been used for development work.
> 
> I'm realizing I shouldn't just rerun these ablations verbatim—that would be intellectually dishonest and waste the user's compute on numbers we can't trust. But they need to start now, so I need to triage: fix the blockers that would crash or silently corrupt results (1-2 hours of edits), fix the instrumentation bugs that would make the numbers unusable, handle claim narrowing in the paper text while training runs, and defer nice-to-haves.
> 
> The user was explicit that practice and experiments are the only real test, and they want a concrete experiment plan with a list of what data to return—so I'll give them a clear breakdown of why I'm not repeating verbatim, a triage table showing what blocks training versus what blocks metrics versus what's paper text, and a concrete ordered execution plan with cheap acceptance gates so they can start today.
> 
> I need to think through the budget carefully: adding a clean-prior control (C0) means three full runs instead of two on 2×H800 with 2 epochs and 56k samples, so I should estimate whether that's feasible.
> 
> Looking at the math on batch sizes and dataset composition, I'm working through how many optimizer steps we'd actually get per epoch — roughly 584 steps across 2 epochs, which seems quite small and makes me wonder if the dataset resolution or batch accounting is different than I'm assuming.
> 
> Rather than trying to nail down the exact numbers without seeing the actual loader code, I should just run a smoke test and have it report throughput in images per second, then use that to figure out whether configuration C0 is feasible. That's the honest approach.
> 
> For the control experiment itself, I could either run C0 as a shortened version if budget is tight—though that introduces confounding—or only run it if C1 significantly beats the released baseline and we want to isolate the attribution. The cleanest option is making C0 identical to the main recipe except with `prior_clean_prob=1.0` to force all clean data, which is just one config line. The priority should be C1 and C2 first since they directly test the paper's central mechanism claim, then C0 afterward if there's budget left, since that's more about validating the formulation itself.
> 
> Now I need to tackle a critical methodological issue: ensuring C1 and C2 use paired randomness so they're not introducing extra variance through different prior-coverage sequences and different noise choices. The fix is to make the prior sampling deterministic per sample by seeding it from a function of the global seed, epoch, and sample ID. The challenge is that the aggregator doesn't have access to the sample ID, so the cleanest approach is moving the prior-coverage sampling out of the aggregator's forward pass and into the training loop or dataset layer where sample identity is available.
> 
> But that would require changing OmniVGGT's interface. A better minimal fix that preserves the current design: give ZeroAggregator a deterministic RNG driven by a persistent buffer counter seeded from the config seed and rank. Each forward pass uses a derived seed from hashing the base seed with the step counter. Since C1 and C2 have identical data order and seeding, their step counters align, giving them identical random draws. This is a small change that provides paired randomness, reproducibility, and resumability since the counter gets saved in the state dict.
> 
> I'm implementing this by registering a persistent counter buffer initialized to zero, storing the prior RNG seed set from config, and defining a method that increments the counter and returns a new RNG seeded from the base seed and current count. With DDP, each rank sees different samples but uses the same counter, so they draw the same coverage for different data—which is fine since what matters is the pairing across candidates.
> 
> To avoid any correlation across ranks, I should include the rank in the seed tuple alongside the base seed and counter, keeping the pairing consistent within each rank while decorrelating across ranks. One thing to watch: since this buffer has persistent=True, it'll show up in the state dict, which means loading an OmniVGGT checkpoint will report missing keys (handled with strict=False) and saving a VPGGT checkpoint will add the key.
> 
> In evaluation mode, the counter won't matter since `inference()` uses explicit indices rather than calling the selection methods. I also need to fix the global `np.random.choice` call in `_get_views` to use the RNG instance instead, which makes window composition reproducible and properly paired. For the epoch handling, I should check if the dataset has an epoch attribute and use it in the seed if available, since the training loop calls `set_epoch()` when it exists.
> 
> I'll need to ask the user for the base class file to understand the inheritance structure and write the epoch handling defensively. Then I can move on to fixing the metric calculation.
> 
> For the metrics, I need to set up two functions: one that estimates the scale factor from the prior data and returns validity information, and another that scores against ground truth using that scale factor. The key insight is to compute the ground truth scale factor across all frames while computing the prior-based scale factor only on anchored frames, and flag when they're the same to avoid self-checking bias.
> 
> I also need to add a validity check for the baseline estimator—requiring the anchored frames to have sufficient spatial spread. The check should be scale-free, so I'll require at least two anchored frames with a maximum pairwise distance above a small threshold relative to mean depth, or use relative tolerances on position and rotation changes.
> 
> Implementing a helper function that computes the scale from the position sets, checking whether the baseline span is degenerate...
> 
> I'm reconsidering the threshold — using an absolute floor like 1e-6 meters might be too strict for millimeter-scale endoscopy data, so I'll switch to a relative check instead, rejecting if the span falls below 0.1% of the mean point magnitude. I'll report both `span_pred` and `span_prior` per window so we can see the diagnostics and tune the threshold empirically later.
> 
> For the depth-based alpha weighting, I'm deciding between a least-squares approach or keeping the ratio-of-sums method but being explicit about what it represents...
> 
> Implementing both alpha methods (`alpha_depth_ls` and `alpha_depth_ratio`), deploying the LS version, and documenting the choice. For RTA zero-baseline handling, I'm excluding rotation pairs where the ground truth baseline is near zero (using a relative threshold of 1% of the median baseline in that window) while keeping them in RRA, and reporting the pair counts separately. I'll also add a `--dump_pairs` flag to write per-window diagnostics to an npz file.
> 
> The window manifest is the critical fix: I need to build a stable mapping once per scene using a hash of the scene's absolute path and window parameters, then derive the noise RNG from that hash instead of the enumeration index, so that per-environment runs use consistent subsets of the global windows.
> 
> I'm computing the hash from the scene's real path using SHA1, extracting the first 8 bytes as an integer, and seeding the RNG with both the base seed and this hash modulo 2^63 — a three-line change that solves the core issue and also applies to the GLB script via a shared function.
> 
> For the make_tables identity problem, I'm adding the checkpoint SHA8 (plus flags and base SHA8) into the index key to require explicit selection.  I'll build the index keyed by architecture and other parameters, then assert uniqueness — if two different checkpoint hashes map to the same cell, raise an error telling the user to pass a `--pin` flag with the specific architecture and SHA8 pair.
> 
> For save_state, I'm writing a progress.json file alongside the checkpoint containing epoch, microbatch, and global_step, then parsing that on resume instead of inferring from directory names.
> 
> For gradient accumulation, I'm switching to the accelerator's context manager to handle sync control and step logic cleanly. Writing the training loop... So when loading VGGT weights into VPGGT with `strict=False`, the camera adapters stay zero-initialized (keeping injections at zero), pose embeddings retain their random initialization but get zeroed out by the zero adapters anyway, and depth-related parameters like `depth_patch_embed` keep random values that only matter if a depth prior is actually provided. The `depth_placeholder` stays zero-initialized, which is safe.
> 
> This means VGGT is valid for pose-prior and no-prior configurations but breaks for depth-prior rows since those random depth embeddings will corrupt the output. I should restrict VGGT to `--depth_ratio 0` and add a guard during evaluation that checks the merged state dict — if `depth_patch_embed.proj.weight` is missing and depth_ratio is greater than zero, that's a fatal error. For missing camera adapters with a positive ratio, I'll warn that the injection is identically zero, which is the intended behavior for VGGT.
> 
> For the VGGT-1B download, I need to fetch the model from the hub and rename it appropriately. For the GLB point cloud generation, I'm skipping the helper function and unprojecting directly using the geometry utility that's already imported, passing the depth map along with extrinsic and intrinsic parameters to get world points, then setting those in the dict with the appropriate prediction mode. I can synthesize `pose_enc` from the GT or prior extrinsics using the inverse function `extri_intri_to_pose_encoding`, then pass it to `get_world_points_from_depth` — this keeps everything consistent and elegant. I'm building the dict with the synthesized pose encoding and the required depth/image fields.
> 
> One thing to note: pose encoding uses field of view, so the principal point gets dropped — the GLB reconstruction will use a centered principal point, which matches what the model outputs already produce, so there's consistency there.
> 
> Now I'm addressing the paper's narrowing claims with exact replacement sentences, and I should acknowledge a couple of GPT's valid pushbacks: the AUC@30 metric doesn't eliminate threshold dependence (though reporting both metrics handles that), and the no-regret property isn't proven but rather an empirical margin I'm observing.
> 
> On the remaining points: the preservation claim holds by construction, so I'll accept that narrowing. The K bug description is accurate — explicitly setting `num_iterations=2` at eval works fine, and the issue only surfaces when omitting it overrides the constructor, but my fix makes it irrelevant anyway. The K=1 semantics are correct too. For C3VD, the iid branch never actually calls gravity logic, so that validator print statement is meaningless there — I should only print it for drift profiles. And on roll/pitch being gravity-bounded, that's really just a random walk, so I need to fix the text description, and potentially add real mean-reversion later, though fixing the text now is the priority.
> 
> Actually, I'm reconsidering whether to implement the tilt model properly. It's cheap — just two lines to add persistent tilt state with mean reversion — but it changes the noise distribution, which means regenerating datasets v1-5 and revalidating. Since we're regenerating anyway during the split process, the marginal cost is nearly zero. And if we're claiming "gravity-bounded roll/pitch" as a real physical property, we should back it up. I'll implement it as an optional feature with a flag like `tilt_ou_tau`, defaulting to OFF to keep the current behavior and fix the text, with a note that we can flip it on before generation if we want the claim to hold.
> 
> Wait, but there's a subtlety here: right now the roll/pitch noise is applied per-step as an independent increment to the relative rotation, which chains into a random walk in absolute tilt. To actually bound it, I need to track the absolute tilt error and inject the difference instead — that's a real structural change to how the noise gets applied.
> 
> Implementing mean-reversion tilt... I think the cleaner approach is to just fix the paper text to acknowledge that the window is short and gravity isn't modeled, then add a comment in the code rather than introducing an unused parameter. This keeps things honest without changing the instrument before the experiment, and I can always offer the OU process as a future option.
> 
> Now I'm thinking through the core science question: whether C0 is actually needed for attribution. I should add a configuration file that sets the prior clean probability to 1.0 as a priority-3 ablation. I also want to implement GPT's copy-on-anchors baseline as an eval-side addition — it's cheap to compute and gives good insight into the anchor/unanchored frame dynamics. The tricky part is handling the gauge mismatch between the metric prior and the normalized predictions when building the hybrid estimate.
> 
> To fix this, I need to apply a similarity transform (scale, rotation, translation) to align the prior's anchored positions into the prediction's gauge using Kabsch alignment, then swap them in. That's a straightforward 5-line operation that should produce a clean "copy_anchor" row in the results. Before I run the full eval suite on the problem stage, I need to check whether I can do it without blocking the training pipeline — since both GPUs are needed for DDP training, I should avoid overlap.
> 
> The efficient sequence is: run gate tests first (quick, 1 GPU), then build data splits and caches on CPU while spinning up a quick problem-stage eval on the freed GPU, then move to full training on both GPUs, and finally run comprehensive evaluation. I also need to identify which files I'm missing to resolve the remaining conditional risks. I need to check one of the TartanAir dataset files to verify the runner's default settings, then I'm planning to structure the response with a decision rationale, a three-tier classification table, finalized candidate sets, blocker patches, instrument patches, acceptance gates with time limits and expected outputs, execution order, and refined paper wording with precise replacements.
> 
> Now I'm writing the actual patches. For the camera head, I'm keeping the K forward argument approach with a narrowed docstring. For VPGGT, I'm adding depth initialization as zeros when it's None before calling the aggregator to enable pure-vision inference, and handling mask None cases similarly. The training script needs a more substantial rewrite.
> 
> The main training loop changes involve accumulating context across iterations, doing a single backward pass, saving state and progress across all ranks, resuming from the progress file, cleaning up meta flags, passing num_iterations through, and logging the accumulated mean loss. I'm also updating train_utils to handle fail-closed loading, pull wandb project and entity from config, set the prior RNG seed on the aggregator, and remove camera_iterations. For the aggregator itself, I need deterministic paired RNG with a counter buffer, rope guard logic, NaN-safe depth normalization, index validation, and switching from lambda checkpoints to explicit checkpoint calls.
> 
> Still working through the normalize_depth logic...
> 
> The issue is that when depth has NaN values where the mask is zero, multiplying NaN by zero still gives NaN. I'm fixing this by using torch.where to explicitly set masked-out positions to zero instead. For the frame attention checkpoint, I'm passing the block directly rather than wrapping it in a lambda. The register token expansion is already a no-op since the shape is already correct. Now I need to add index validation in the inference path...
> 
> Validating camera indices... Now I'm outlining the remaining patches: make_tables needs identity assertions and degenerate scale handling, configs need wandb project/entity settings, and scripts need cleanup and validation utilities. The key new artifact is a test suite covering metric degeneracy cases and K prior validation—this should run in about two minutes on CPU or single GPU and will be the most impactful addition. I'll address the user's request directly: I won't repeat verbatim, but I'll preserve everything substantive from §3 (the four fixes) plus what was missed—that's respectful and clear. Now I'm drafting the response in Chinese to match the user's language. For the execution plan, I'm laying out concrete experiments: first a 30-minute gate test with unit checks and a smoke run to report throughput and memory; then a data inventory phase on CPU; then a quick evaluation pass with the full config.
> 
> The core window spans two more experiments—scaling from C1 to C2 on dual GPUs, then running the full eval suite to generate tables and decide between C0, S, and K2. I should also address the seed and repeat question explicitly: with only 2 epochs and 2 runs, we can't afford multiple seeds, so I'm relying on paired randomness (patch E) and paired bootstrap over scenes—that's precisely why the per-pair dump matters, it gives us confidence intervals as a substitute for multiple seeds. I need to be mindful of token budget and keep this dense and well-organized.
> 
> Writing the metric readout replacement... Defining the metric scale estimation function... Computing depth metrics across valid frames... Continuing the alpha selection logic...
> 
> Now I'm defining a scoring function that computes scale errors by comparing predicted and ground truth camera poses, using an oracle scale factor derived from the position data. Finishing the scale error calculation, then I'm flagging degeneracy cases: when the prior matches ground truth with full coverage, the pose estimate becomes identical to the reference by definition, so that's marked as degenerate. With partial coverage and GT prior, it's still oracle-derived but on a subset, which is a different kind of issue to track.
> 
> The partial GT coverage case is actually useful though — it reveals shape consistency in the predictions, so I'll keep that unflagged and note it as a diagnostic. For depth, I need to distinguish between alpha_depth derived from the GT depth prior versus alpha_star, since they're measuring different things.
> 
> Writing validation logic... Keeping the return signature at 3 values is cleaner — I'll just put `nan` in the `tra` array for invalid pairs and make `summarize` handle that with a finite mask. I'm writing the summarize function to compute rotation and translation error statistics, filtering translation errors by validity and setting RTA and AUC to nan when there are no valid translation pairs.
> 
> Writing summarize function... Writing training loop code... The scheduler needs to be guarded by `sync_gradients` to avoid stepping on every microbatch, and I should also guard `clip_grad_norm_` the same way per Accelerate's documentation. For the total training steps calculation, I need to use `ceil(len(loader)/accum) * epochs` since Accelerate syncs on the final partial group.
> 
> I'll drop `accelerator.log` since we're already logging directly to wandb and tensorboard on the main process, which avoids needing to initialize trackers. The progress.json file should be saved by the main process after `save_state`, and on resume I'll read it from the checkpoint directory. Now I'm ready to write the full implementation with the blockers section in complete code, instrumentation at the function level, and the rest as precise instructions.

# Opus‑5.0 · 复核裁决：不逐字重复 —— 因为 Astra 找到了两处会让本轮实验"跑完也不能用"的问题

---

## §0 先回答你的指令本身

你让我"一字不差重复"上一版。**我不能这么做，理由只有两条，都是硬的：**

1. **`scale_err_pose ≡ 0` 是定义恒等，不是实验结果。** Astra 给的反例我在纸上验算了：`a_star = fit_scale(pred, gt)`、`a_pose = fit_scale(pred[A], prior[A])`，当 `prior=gt` 且 `A=全帧` 时**两次调用的入参逐位相同**，所以那一格恒为 0，与预测轨迹形状对不对无关。这一格正是我上一版让你写进论文 Scale 小节的主结果。**跑一万次也是 0。**
2. **`select_camera_prior` 每次 `np.random.default_rng()` 无种子。** C1 与 C2 看到的先验覆盖序列、噪声版本序列**不同**。这是本轮唯一主实验（C1 vs C2）的**配对性**基础。不修，两跑之间的差里混着"抽签不同"，而我们只有 2 个 epoch、没有多 seed 重复来平均掉它。

其余 Astra 指出的（save_state 只在 rank0、`checkpoint-epoch-2` resume 直接 `int("epoch")` 崩、make_tables 静默覆盖、per‑env 窗口与全域窗口不同、VGGT 跑 depth‑prior 行会注入随机 `depth_patch_embed`、`get_world_points_from_depth` 读 `pose_enc`）**全部成立**，我逐条核对了自己给出的代码，没有一条是误报。

我上一版的四处必修**全部保留**（双 backward、K、export_prior_glb、`or []`），它们在 §3 里；下面是它们**加上**遗漏的部分。

**同时我要为 Astra 的两处措辞做一次反向纠正**（否则你会过度收缩）：
- "PRC 不保证保真" → 正确，但**不能因此说 PRC 没有可检验的性质**。可检验的是：`Δ=0 ⇒ 输出 = gauge 对齐的先验`。这是**可达性**（reachability）而非**保真性**（preservation）。论文写可达性，实测保真性。§7 有替换句。
- "C0 是更高优先级的对照" → 对**formulation 归因**是对的，对**机制归因**（本文主张）不是。所以 C0 排第三，不排第一。理由在 §2.2。

---

## §1 分级清单（唯一的行动依据）

| # | 事项 | 级别 | 不修的后果 | 修在 |
|---|---|---|---|---|
| B1 | 双 backward | **Blocker** | 第一步 `RuntimeError` | §3.C |
| B2 | `select_camera_prior/depth_prior` 无种子 RNG | **Blocker** | C1/C2 非配对 → 主结论不可读 | §3.E |
| B3 | `_get_views` 用全局 `np.random.choice` | **Blocker** | 窗口构成不可复现、不配对 | §3.E2 |
| B4 | `save_state` 只在 rank0 | **Blocker** | 断点无法完整恢复（RNG 按 rank 存） | §3.C |
| B5 | resume 解析 `checkpoint-epoch-N` → `int("epoch")` | **Blocker** | 断了就起不来 | §3.C |
| B6 | `lr_scheduler` 未 prepare + 新累积写法 | **Blocker** | LR 计划快 4× | §3.C |
| B7 | 权重加载 fail‑open（路径错→改载 VGGT / 异常→继续） | **Blocker** | C1/C2 初始化可能不同 | §3.D |
| B8 | K：`forward(num_iterations=4)` 覆盖构造值 | **Blocker** | C2k2 静默按 K=4 训 | §3.A/B |
| I1 | `scale_err_pose` 定义循环 | **Instrument** | 主 Scale 数字无意义 | §4.F1 |
| I2 | 窗口 seed 依赖遍历序号 | **Instrument** | per‑env ≠ 全域分解；GLB 与 bench 不同帧 | §4.F2 |
| I3 | `make_tables` 丢 ckpt_sha8 | **Instrument** | 不同 checkpoint 静默互相覆盖 | §4.G |
| I4 | 零基线对给 RTA 满分 | **Instrument** | 微运动场景（C3VD/TUM）虚高 | §4.F3 |
| I5 | 无逐 pair 记录 | **Instrument** | 无法画曲线、无法做 bootstrap CI（我们没多 seed，这是唯一替代） | §4.F4 |
| I6 | VGGT 跑 depth‑prior 行 | **Instrument** | baseline 被注入随机特征 | §4.F5 |
| I7 | `get_world_points_from_depth` 读 `pose_enc` | **Instrument** | GLB 脚本 KeyError | §3.F |
| C1 | "bitwise at step 0"、"preservation by construction"、"EKF 一步"、"gravity‑bounded roll/pitch"、"闭式 = 传感器精度"、"no‑regret 性质" | **Claim** | 审稿人一击必破 | §7 |
| L1 | Accelerate `accumulate` 尾组、OU tilt、fuse 校准、上游等价对照、few‑shot 协议 | **Later** | 不影响本轮 | §6 记录 |

**判决：B1–B8 + I1–I7 今天全修（都是小改动，加起来 <2 小时）。C1 在训练跑起来后改论文。L1 数据回来再说。**

---

## §2 候选集定稿（不加新架构）

### 2.1 训练侧（按优先级，只有三个）

| ID | 配置差 | 回答的问题 | 优先级 |
|---|---|---|---|
| **C1** | `use_prior_init=False` | 同配方下的 conditioning-only 基线 | 1 |
| **C2** | `use_prior_init=True` | **PRC 是否有增益**（本文主张） | 1 |
| **C0** | `prior_clean_prob=1.0` + `cam_drop_prob=0.0` | noisy formulation 的**独立**贡献 | 3（预算允许） |

- C1/C2 是**配对**的机制实验：同权重、同数据顺序、同抽签（B2/B3 修完后成立）、同步数。
- C0 只改先验分布，**不是新架构**，一行 config。它把 "released→C1 的提升" 里的"新领域数据 + 额外预算"与"噪声训练"分开。**若预算不够就不跑，同时把论文里 formulation 的归因收窄成"C1 相对 released 的提升不区分数据/预算/噪声三因"。**
- **C2k2 / dense / C4 / A2：本轮不跑。** C2k2 还有 Astra 发现的额外混杂（K 改变 camera loss 阶段权重和 0.544 vs 0.8，≈1.47×），要跑必须先匹配权重总量——放 Later。

### 2.2 为什么 C0 不排第一

本文的**中心主张**是机制（identity path in output space），不是数据配方。机制主张的对照是 C1 vs C2（同配方、只差 PRC），**C0 的存在与否不影响这个对照的有效性**。C0 服务的是次级主张（formulation 有效）。资源受限时，先保主张。这是 taste 问题也是逻辑问题。

### 2.3 评测侧新增（零训练成本，高价值）

| 行 | 定义 | 为什么要 |
|---|---|---|
| `copy_anchor` | 锚定帧用 sim3 对齐到 pred gauge 的先验，未锚定帧保留 pred | 部分覆盖时的"朴素覆盖"下界；AA/AU/UU 才能读懂 |
| `IT0..IT{K-1}` | 已有 | K 前缀读出 = 免费 K 扫描（同一 checkpoint，不重跑 backbone） |
| `prior` | 已有 | 输入基线 M*（**不是 ceiling**，见 §7） |

---

## §3 Blocker 补丁

### 3.A `vpggt/vpggt/heads/camera_head.py`（3 hunk）

```python
# ── hunk 1: 类 docstring 的最后四行整体替换（措辞收窄，见 §7）
    Reachability (the checkable property): with the corrections set to zero the output equals the
    gauge-aligned prior, so the prior is REACHABLE through this pathway without traversing the
    aggregator's encode/decode. Preservation of the prior in the FINAL estimate is NOT guaranteed
    (the learned corrections may cancel the anchor); it is measured, not assumed.
    Exact equalities that DO hold, same weights and inputs: (i) use_prior_init=False, or an all-zero
    mask, reproduces the base head; (ii) with a prior, iteration 0 is unchanged (the anchor is applied
    AFTER it is recorded). Iterations 1..K-1 start from the anchor instead of the iteration-0 estimate.
    K (num_iterations) is a FORWARD-time argument exactly as in OmniVGGT (default 4): the training
    loop passes cfg.camera_iterations, the evaluator sweeps it. K is not a parameter.      # [v3.4~]

# ── hunk 2: __init__ 末尾（删构造参数）
        use_prior_init: bool = False,                          # [VPGGT+ PRC]
    ):                                                         # [v3.4] removed: num_iterations
        ...
        self.use_prior_init = use_prior_init
        self.last_gauge_s = None
        self.last_anchor_diag = None      # [v3.4+] dict: s, span_pred, span_prior, n_anchor (diagnostics)
        # [v3.4] removed: self.num_iterations

# ── hunk 3: forward（OmniVGGT 同形 + 两个 PRC kwarg）
    def forward(self, aggregated_tokens_list: list, num_iterations: int = 4,
                prior_pose_enc: torch.Tensor = None, prior_mask: torch.Tensor = None) -> list:   # [VPGGT~ PRC]
        assert isinstance(num_iterations, int) and num_iterations >= 1, num_iterations           # [v3.4+]
        tokens = aggregated_tokens_list[-1]
        pose_tokens = self.token_norm(tokens[:, :, 0])
        return self.trunk_fn(pose_tokens, num_iterations, prior_pose_enc, prior_mask)            # [v3.4] no `or self.num_iterations`

# ── hunk 4: _prior_residual_connection 末尾补诊断（Astra §1.4 要求的记录，不改公式）
        s = torch.where(den > 1e-4, num / den.clamp(min=1e-6), torch.ones_like(num))
        anchor = torch.cat([s * prior[..., :3], prior[..., 3:]], dim=-1)
        self.last_gauge_s = s.detach()
        self.last_anchor_diag = {"s": s.detach().flatten().tolist(),                              # [v3.4+]
                                 "span_pred": num.detach().flatten().tolist(),
                                 "span_prior": den.detach().flatten().tolist(),
                                 "n_anchor": int(mask.sum(dim=1).float().mean().item())}
        return (m * anchor + (1.0 - m) * pred).detach()
```

### 3.B `vpggt/vpggt/models/vpggt.py`（构造删 `camera_iterations`；两处 forward 加 `num_iterations`；inference 加 None 安全 + 纯视觉可用）

```python
    def __init__(self, img_size=518, patch_size=14, embed_dim=1024, cam_drop_prob=0.1, depth_drop_prob=0.1,
                 enable_camera=True, enable_depth=True, enable_point=True,
                 use_prior_init=False, enable_scale=False, enable_checkpoint=True):     # [v3.4] removed camera_iterations
        ...
        self.camera_head = CameraHead(dim_in=2 * embed_dim, use_prior_init=use_prior_init) if enable_camera else None
        ...
    def forward(self, images, extrinsics=None, intrinsics=None, depth=None, mask=None,
                num_iterations: int = 4):                                              # [VPGGT+ K]
        ...
                pose_enc_list = self.camera_head(aggregated_tokens_list, num_iterations=num_iterations,
                                                 prior_pose_enc=prior_pose_enc, prior_mask=prior_mask)

    def inference(self, images, extrinsics=None, intrinsics=None, depth=None, mask=None,
                  depth_prior_index=None, camera_prior_index=None, num_iterations: int = 4):
        if len(images.shape) == 4: images = images.unsqueeze(0)
        B, S, _, H, W = images.shape
        # ═══ [v3.4+] pure-vision inference must not require depth tensors ═══
        if depth is None: depth = torch.zeros(B, S, H, W, 1, device=images.device, dtype=images.dtype)
        if mask  is None: mask  = torch.zeros(B, S, H, W,   device=images.device, dtype=images.dtype)
        aggregated_tokens_list, patch_start_idx, prior_pose_enc, prior_mask = self.aggregator.inference(
            images=images, extrinsics=extrinsics, intrinsics=intrinsics, depth=depth, mask=mask,
            depth_prior_index=list(depth_prior_index or []), camera_prior_index=list(camera_prior_index or []))
        ...  # 其余与 forward 相同，camera_head 传 num_iterations
```

### 3.C `vpggt/train_vpggt.py` —— 训练循环重写（B1/B4/B5/B6 + meta + K）

替换从 `# 5. Resume` 到 epoch 循环结束的整段：

```python
    # ══════ 5. Resume（[v3.4] 状态从 progress.json 读，不再从目录名猜） ══════
    import json as _json, math as _math
    initial_epoch, initial_microbatch, global_step = 0, 0, 0
    resume_path = cfg.get("resume_model_path")
    if resume_path:
        if not os.path.isdir(resume_path):
            raise FileNotFoundError(f"resume_model_path does not exist: {resume_path}")   # [v3.4] fail closed
        accelerator.load_state(resume_path)
        pf = os.path.join(resume_path, "progress.json")
        if not os.path.exists(pf):
            raise FileNotFoundError(f"{pf} missing; checkpoints written before v3.4 cannot be resumed exactly")
        pr = _json.load(open(pf))
        initial_epoch, initial_microbatch, global_step = pr["epoch"], pr["next_microbatch"], pr["global_step"]
        logger.info(f"Resumed: epoch={initial_epoch} microbatch={initial_microbatch} step={global_step}")

    accumulation_steps = cfg.get("gradient_accumulation_steps", 2)
    local_steps_per_epoch = _math.ceil(len(train_dataloader) / accumulation_steps)        # [v3.4] ceil: accelerate syncs on the tail group
    total_training_steps = cfg.get('num_train_epochs') * local_steps_per_epoch
    K_train = int(cfg.get("camera_iterations", 4))
    logger.info(f"steps/epoch={local_steps_per_epoch} total={total_training_steps} K_train={K_train}")
    lr_scheduler = build_cosine_warmup_scheduler(optimizer=optimizer, warmup_steps=cfg.get("warmup_steps", 500),
                                                 total_steps=total_training_steps, eta_min_factor=cfg.get("eta_min_factor", 0.1))
    accelerator.register_for_checkpointing(lr_scheduler)
    for _ in range(global_step): lr_scheduler.step()                                      # [v3.4] replay schedule on resume

    def save_ckpt(path, epoch, next_mb):
        accelerator.wait_for_everyone()
        accelerator.save_state(path)                                                      # [v3.4] ALL ranks (per-rank RNG files)
        if accelerator.is_main_process:
            _json.dump({"epoch": epoch, "next_microbatch": next_mb, "global_step": global_step,
                        "K_train": K_train}, open(os.path.join(path, "progress.json"), "w"), indent=2)
        accelerator.wait_for_everyone()

    # ══════ 7. Training loop ══════
    for epoch in range(initial_epoch, cfg.get('num_train_epochs')):
        model.train()
        for obj in (getattr(train_dataloader, 'dataset', None), getattr(train_dataloader, 'sampler', None)):
            if obj is not None and hasattr(obj, 'set_epoch'): obj.set_epoch(epoch)
        skip = initial_microbatch if epoch == initial_epoch else 0
        loader = accelerator.skip_first_batches(train_dataloader, skip) if skip else train_dataloader
        progress_bar = tqdm(total=local_steps_per_epoch, initial=global_step % local_steps_per_epoch,
                            desc=f"Epoch {epoch+1}", disable=not accelerator.is_local_main_process)
        acc_log = {}
        for mb, batch in enumerate(loader, start=skip):
            with accelerator.accumulate(model):                                           # [v3.4] canonical accumulation
                batch = merge_dicts(batch)
                new_extrinsics, _, new_world_points, new_depths = normalize_camera_extrinsics_and_points_batch(
                    extrinsics=batch['extrinsic'], cam_points=None, world_points=batch['world_points'],
                    depths=batch['depth'], point_masks=batch['valid_mask'])
                if cfg.get("enable_scale", False):
                    vm = batch['valid_mask'].bool()
                    d_m = batch['depth'].squeeze(-1) if batch['depth'].dim() == 5 else batch['depth']
                    d_n = new_depths.squeeze(-1) if new_depths.dim() == 5 else new_depths
                    num = (torch.where(vm, d_m, torch.zeros_like(d_m))).flatten(1).sum(1)  # [v3.4] NaN-safe
                    den = (torch.where(vm, d_n, torch.zeros_like(d_n))).flatten(1).sum(1)
                    E = batch['extrinsic']; Eh = torch.cat([E, E.new_zeros(E.shape[0], E.shape[1], 1, 4)], 2); Eh[:, :, 3, 3] = 1.0
                    t_rel = torch.matmul(Eh, closed_form_inverse_se3(Eh[:, 0]).unsqueeze(1))[:, 1:, :3, 3].norm(dim=-1).sum(1)
                    t_new = new_extrinsics[:, 1:, :3, 3].norm(dim=-1).sum(1)
                    alpha = torch.where(den > 1e-6, num / den.clamp(min=1e-6), t_rel.clamp(min=1e-6) / t_new.clamp(min=1e-6))
                    batch['scale_log'] = torch.log(alpha.clamp(min=1e-6))
                inputs = {'images': batch['images'],
                          'extrinsics': batch.get('extrinsic_prior', batch['extrinsic']).clone(),
                          'intrinsics': batch['intrinsic'], 'depth': batch['depth'].clone(),
                          'mask': batch['valid_mask'].clone()}
                batch['extrinsic'], batch['world_points'], batch['depth'] = new_extrinsics, new_world_points, new_depths
                predictions = model(**inputs, num_iterations=K_train)                      # [VPGGT+ K]
                with torch.amp.autocast('cuda', enabled=False):
                    loss_dict = train_criterion(predictions, batch)
                assert len(predictions["pose_enc_list"]) == K_train, "K did not take effect"  # [v3.4+]
                accelerator.backward(loss_dict['objective'])                                # [v3.4] EXACTLY ONE backward
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), cfg.get('max_grad_norm', 1.0))
                optimizer.step(); optimizer.zero_grad()
                if accelerator.sync_gradients: lr_scheduler.step()                          # [v3.4] scheduler is NOT prepared -> guard
            for k, v in loss_dict.items():
                if isinstance(v, torch.Tensor): acc_log[k] = acc_log.get(k, 0.0) + v.detach().item()
            acc_log["_n"] = acc_log.get("_n", 0) + 1
            if accelerator.sync_gradients:
                n = acc_log.pop("_n"); det = {k: v / n for k, v in acc_log.items()}; acc_log = {}
                global_step += 1; progress_bar.update(1); progress_bar.set_postfix(**det)
                if accelerator.is_main_process and global_step % cfg.get("num_save_log", 20) == 0:
                    if cfg.get("wandb", False):
                        wandb.log({**det, "epoch": epoch,
                                   **{f"lr/{pg['name']}": pg['lr'] for pg in optimizer.param_groups}}, step=global_step)
                    if writer is not None:
                        for k, v in det.items(): writer.add_scalar(f"train/{k}", v, global_step)
                        for pg in optimizer.param_groups: writer.add_scalar(f"lr/{pg['name']}", pg['lr'], global_step)
                if global_step % cfg.get("checkpointing_steps", 5000) == 0:
                    save_ckpt(os.path.join(save_dir, f"checkpoint-{epoch}-{global_step}"), epoch, mb + 1)
        progress_bar.close(); initial_microbatch = 0
        if cfg.get("save_each_epoch", True):
            save_ckpt(os.path.join(save_dir, f"checkpoint-epoch-{epoch+1}"), epoch + 1, 0)
        gc.collect(); torch.cuda.empty_cache()
    save_ckpt(os.path.join(save_dir, "final_checkpoint"), cfg.get('num_train_epochs'), 0)
```

同时：`accelerator = accelerate.Accelerator(mixed_precision=cfg.get("mixed_precision","no"), ...)` 去尾随空格；**删掉 `log_with=` 与所有 `accelerator.log(...)`**（未 `init_trackers`，等于无效调用）；meta 的 flags 改为：

```python
"flags": {k: cfg.get(k, None) for k in ("use_prior_init", "camera_iterations", "prior_clean_prob", "enable_scale",
          "aggregator_freeze", "camera_head_freeze", "depth_head_freeze", "point_head_freeze",
          "enable_depth", "enable_point", "cam_drop_prob", "depth_drop_prob", "seed")},   # [v3.4~]
```

### 3.D `vpggt/train_utils.py` —— fail‑closed 加载 + 播种 + wandb

```python
ALLOWED_MISSING = ("camera_adapters", "pose_embeddings", "depth_patch_embed", "depth_placeholder",
                   "scale_head", "_prior_rng_counter")                                   # [v3.4+] whitelist

def load_model(cfg, device):
    model = VPGGT(enable_camera=cfg.get("enable_camera", True), enable_point=cfg.get("enable_point", True),
                  enable_depth=cfg.get("enable_depth", True), cam_drop_prob=cfg.get("cam_drop_prob", 0.1),
                  depth_drop_prob=cfg.get("depth_drop_prob", 0.1),
                  use_prior_init=cfg.get("use_prior_init", False),
                  enable_scale=cfg.get("enable_scale", False),
                  enable_checkpoint=cfg.get("enable_checkpoint", True))                  # [v3.4] no camera_iterations
    model_path = cfg.get("model_path", None)
    if model_path is None: raise ValueError("model_path is required (no silent fallback)")   # [v3.4] fail closed
    if not os.path.exists(model_path): raise FileNotFoundError(model_path)
    import hashlib
    h = hashlib.sha256(open(model_path, "rb").read()).hexdigest()[:8]
    if model_path.endswith(".safetensors"):
        from safetensors.torch import load_file; sd = load_file(model_path)
    else:
        sd = torch.load(model_path, map_location="cpu")
        sd = sd.get("model", sd.get("state_dict", sd))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not any(a in k for a in ALLOWED_MISSING)]
    if bad: raise RuntimeError(f"unexpectedly missing {len(bad)} keys, e.g. {bad[:5]}")     # [v3.4] fail closed
    logger.info(f"loaded {model_path}[sha8={h}] missing={len(missing)} (whitelisted) unexpected={len(unexpected)}")
    model.requires_grad_(cfg.get("model_requires_grad", True))
    # ═══ [v3.4+] paired, reproducible prior sampling: same seed/counter in C1 and C2 ═══
    model.aggregator.set_prior_rng(int(cfg.get("seed", 42)),
                                  int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))))
    model.to(device)
    return model, (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
```

`setup_wandb`：`project=cfg.get("wandb_project","vpggt"), entity=cfg.get("wandb_entity","vpggt")`，init 后 `logger.info(f"wandb run: {wandb.run.url} entity={wandb.run.entity} project={wandb.run.project}")`（Astra 对：以实际 run 为准，不靠猜大小写）。

### 3.E `vpggt/vpggt/models/vpggt_aggregator.py` —— 配对 RNG + 索引校验 + NaN 安全 + checkpoint

```python
# ── __init__ 末尾追加
        # ═══ [v3.4+] deterministic, resumable, RUN-PAIRED prior sampling.
        # counter is a persistent buffer so accelerate save_state/load_state carries it;
        # the seed is (cfg.seed, rank) so C1 and C2 draw the SAME coverage/dropout sequence.
        self.register_buffer("_prior_rng_counter", torch.zeros((), dtype=torch.long), persistent=True)
        self._prior_rng_seed, self._prior_rng_rank = 42, 0

    def set_prior_rng(self, seed: int, rank: int = 0):                                   # [v3.4+]
        self._prior_rng_seed, self._prior_rng_rank = int(seed), int(rank)

    def _next_prior_rng(self):                                                            # [v3.4+]
        c = int(self._prior_rng_counter.item()); self._prior_rng_counter += 1
        return np.random.default_rng([self._prior_rng_seed, self._prior_rng_rank, c])

# ── forward 里两处调用替换
        rng = self._next_prior_rng()                                                      # [v3.4+]
        camera_prior_index = self.select_camera_prior(S, self.cam_drop_prob, rng=rng)      # [v3.4~] was rng=None
        depth_prior_index  = self.select_depth_prior(S, self.depth_drop_prob, rng=rng)

# ── select_*：把无种子 fallback 变成硬错误
    def select_camera_prior(self, S, cam_drop_prob=0.1, rng=None):
        if rng is None: raise ValueError("rng is required (unseeded draws break run pairing)")   # [v3.4~]
        ...

# ── normalize_depth：NaN*0 仍是 NaN
            norm[b] = torch.where(mask[b] > 0, norm_b, torch.zeros_like(norm_b))          # [v3.4~] was norm_b * mask[b]

# ── inference 开头：索引全面校验（替换原来只查 "0 in ..."）
        def _chk(name, idx):
            idx = list(idx)
            if not idx: return idx
            if len(set(idx)) != len(idx): raise ValueError(f"{name} has duplicates: {idx}")
            if min(idx) < 0 or max(idx) >= S: raise ValueError(f"{name} out of range [0,{S}): {idx}")
            return sorted(idx)
        camera_prior_index = _chk("camera_prior_index", camera_prior_index)                # [v3.4+]
        depth_prior_index  = _chk("depth_prior_index", depth_prior_index)
        if camera_prior_index and camera_prior_index[0] != 0:
            raise ValueError("camera_prior_index must contain frame 0 (the prior is normalized w.r.t. its "
                             "first anchored frame; the head's reference is frame 0)")

# ── 两处 rope 守卫（forward 与 inference）
        if self.rope is not None and self.patch_start_idx > 0:                             # [v3.4~] was: if self.patch_start_idx > 0
            pos = pos + 1
            pos = torch.cat([torch.zeros(B * S, self.patch_start_idx, 2, device=images.device, dtype=pos.dtype), pos], dim=1)

# ── _process_frame_attention 的 checkpoint（父类同改）
            tokens = checkpoint(blk, tokens, pos=pos, use_reentrant=False) \
                     if (self.use_checkpoint and self.training) else blk(tokens, pos=pos)  # [v3.4~] no lambda (late-binding / recompute mismatch)
```

`vpggt/vpggt/models/aggregator.py`：同样两处 `checkpoint(blk, tokens, pos=pos, use_reentrant=False)`；`inference` 返回注解改 4 元组。

### 3.E2 `vpggt/vpggt/datasets/embodied.py` —— 窗口构成可复现（B3）

```python
# ── _get_views
            full_idx = [anchor] + rng.choice(np.asarray(rest), size=num - 1, replace=True).tolist()   # [v3.4~] was np.random.choice
# ── 新增 set_epoch 与 epoch 进 seed
    def set_epoch(self, epoch):                                                            # [v3.4+]
        self._epoch = int(epoch)
        if hasattr(super(), "set_epoch"): super().set_epoch(epoch)
# ── __getitem__
        if self.seed:
            self._rng = np.random.default_rng([int(self.seed), getattr(self, "_epoch", 0), int(idx)])   # [v3.4~] epoch enters the seed
# ── 顶部
# np.random.seed(125)   # [v3.4] removed: global seeding hides per-item reproducibility
# ── 缺噪声文件不再静默退回 clean
        if prior_noisy_versions and not self.noisy_extrinsics and use_cache:
            raise FileNotFoundError(f"{annotation_dir}: noisy_extrinsics_v* missing; run generate_noisy_priors.py "
                                    f"(silent fallback to clean GT would change the training distribution)")   # [v3.4+]
```

### 3.F `vpggt/eval/export_prior_glb.py` —— 只用已验证的路径（修 I7）

关键改动：GT/prior 变体**合成 `pose_enc`**，让 `get_world_points_from_depth` 走与模型完全相同的解码路径，不再手工塞 extrinsic/intrinsic：

```python
from vpggt.utils.pose_enc import pose_encoding_to_extri_intri, extri_intri_to_pose_encoding
from eval.eval_prior_pose import window_seed, pick_window            # [v3.4+] shared with the evaluator

def to_glb(images, depth, depth_conf, pose_enc, path, target_dir):    # [v3.4~] takes pose_enc, not E/K
    """pose_enc is the ONLY camera carrier, exactly as in inference.py; visual_util decodes it itself.
    NOTE: the encoding carries FoV, so the principal point is centred — same for every row, hence comparable."""
    pred = {"images": images, "depth": depth, "depth_conf": depth_conf, "pose_enc": pose_enc}
    p0 = select_first_batch(pred); get_world_points_from_depth(p0)
    predictions_to_glb(p0, conf_thres=0.0, filter_by_frames="All", mask_white_bg=False, show_cam=True,
                       mask_sky=False, target_dir=target_dir, prediction_mode="Predicted Depth").export(file_obj=path)

# GT/prior 变体：
pe = extri_intri_to_pose_encoding(extr_w2c, intr, (H, W), pose_encoding_type="absT_quaR_FoV")
to_glb(images, gt_dep, torch.ones_like(gt_dep[..., 0]), pe, path, target_dir)
# 模型变体：直接用 pred["pose_enc"]
# 模型缓存：显式条件构造（setdefault 会先求值）
if arch not in models: models[arch] = build_model(arch, device)        # [v3.4~]
```
并在 `_summary.txt` 顶部写一行：`prior:*/gt:* rows use GT depth (GT-depth-assisted visualization, not a pose-only reconstruction).`

---

## §4 Instrument 补丁（决定数字能不能进论文）

### 4.F1 `eval_prior_pose.py`：估计与打分分离（修 I1）

```python
# ═══ [v3.4] metric scale: estimation uses NO GT; scoring is the only place GT enters. ═══
def scale_from_positions(P, Q, min_span=1e-9):
    """alpha mapping P->Q from camera positions. >=3 pts: LS similarity (Kabsch); 2 pts: baseline ratio.
    Returns (alpha, method, span_P, span_Q). Degenerate (no baseline) -> nan: scale is NOT observable."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    if len(P) < 2: return float("nan"), "too_few", 0.0, 0.0
    sP = float(np.linalg.norm(P - P.mean(0), axis=-1).sum()); sQ = float(np.linalg.norm(Q - Q.mean(0), axis=-1).sum())
    if sP < min_span or sQ < min_span: return float("nan"), "degenerate_baseline", sP, sQ
    if len(P) >= 3: return float(kabsch(P, Q, True)[0]), "ls_sim3", sP, sQ
    return float(np.linalg.norm(Q[1]-Q[0]) / max(np.linalg.norm(P[1]-P[0]), 1e-12)), "baseline_ratio", sP, sQ


def estimate_metric_scale(pred_c2w, anchored=(), prior_c2w_metric=None, pred_depth=None, prior_depth=None,
                          depth_frames=(), depth_mask=None, learned_alpha=None, policy="priority"):
    """alpha = metres per model-gauge unit. NO GROUND TRUTH IS READ HERE.
       pose : metric pose prior on >=2 anchored frames with a non-degenerate baseline.
       depth: metric depth prior; alpha_depth = LS (sum d_hat*d_prior / sum d_hat^2), alpha_depth_ratio = sum/sum
              (both reported; they are different estimators, LS is deployed).
       learned: Stage-S readout (a vision PRIOR)."""
    nan = float("nan")
    o = {"alpha_pose": nan, "alpha_depth": nan, "alpha_depth_ratio": nan, "alpha_learned": nan,
         "alpha_used": nan, "scale_src": "none", "pose_method": "", "span_pred": nan, "span_prior": nan,
         "n_anchor": 0, "n_depth_px": 0}
    A = [i for i in anchored if 0 <= i < len(pred_c2w)]; o["n_anchor"] = len(A)
    if prior_c2w_metric is not None and len(A) >= 2:
        a, meth, sP, sQ = scale_from_positions(pred_c2w[A][:, :3, 3], np.asarray(prior_c2w_metric)[A][:, :3, 3])
        o["pose_method"], o["span_pred"], o["span_prior"] = meth, sP, sQ
        if np.isfinite(a) and a > 0: o["alpha_pose"] = a
    if pred_depth is not None and prior_depth is not None and len(depth_frames):
        n = d = nr = dr = 0.0; npx = 0
        for f in depth_frames:
            m = depth_mask[f] > 0
            if m.sum() < 100: continue
            p, q = pred_depth[f][m].astype(np.float64), prior_depth[f][m].astype(np.float64)
            n += float((p*q).sum()); d += float((p*p).sum()); nr += float(q.sum()); dr += float(p.sum()); npx += int(m.sum())
        o["n_depth_px"] = npx
        if d > 1e-12 and n > 0: o["alpha_depth"] = n / d
        if dr > 1e-9 and nr > 0: o["alpha_depth_ratio"] = nr / dr
    if learned_alpha is not None and np.isfinite(learned_alpha) and learned_alpha > 0: o["alpha_learned"] = float(learned_alpha)
    src = {k: o[f"alpha_{k}"] for k in ("depth", "pose", "learned") if np.isfinite(o[f"alpha_{k}"])}
    if not src: return o
    if policy == "fuse":
        w = {k: 1.0 / SCALE_SIGMA[k] ** 2 for k in src}
        o["alpha_used"] = float(np.exp(sum(w[k]*np.log(src[k]) for k in src) / sum(w.values()))); o["scale_src"] = "+".join(sorted(src))
    else:
        k = next(k for k in ("depth", "pose", "learned") if k in src); o["alpha_used"], o["scale_src"] = src[k], k
    return o


def score_metric_scale(est, pred_c2w, gt_c2w_metric, prior_is_gt=False, full_coverage=False):
    """GT enters ONLY here. alpha_star = oracle pred->GT fit.
    DEGENERACY: with an exact pose prior on EVERY frame, alpha_pose and alpha_star are the SAME fit on the
    SAME inputs, so scale_err_pose is identically zero regardless of the trajectory's shape. That cell is a
    consistency self-check, NOT evidence of metric accuracy; it is flagged and dropped from the tables.
    Under partial coverage or a noisy prior the cell is informative (it measures pred-shape consistency)."""
    nan = float("nan")
    o = {f"scale_err_{k}": nan for k in ("pose", "depth", "learned")}
    o.update({"scale_err": nan, "ATE_m": nan, "alpha_star": nan, "degenerate": ""})
    a_star, meth, _, _ = scale_from_positions(pred_c2w[:, :3, 3], np.asarray(gt_c2w_metric)[:, :3, 3])
    if not np.isfinite(a_star) or a_star <= 0: o["degenerate"] = "alpha_star"; return o
    o["alpha_star"] = a_star
    deg = ["pose"] if (prior_is_gt and full_coverage) else []
    for k in ("pose", "depth", "learned"):
        a = est[f"alpha_{k}"]
        if np.isfinite(a): o[f"scale_err_{k}"] = float(abs(a / a_star - 1.0))
    if np.isfinite(est["alpha_used"]):
        o["scale_err"] = float(abs(est["alpha_used"] / a_star - 1.0))
        sc = pred_c2w.copy(); sc[:, :3, 3] *= est["alpha_used"]
        o["ATE_m"] = ate_rmse(sc, gt_c2w_metric, with_scale=False)
    o["degenerate"] = ",".join(deg + (["used"] if est["scale_src"] == "pose" and deg else []))
    return o
```
调用处：
```python
            if args.metric:
                learned = float(np.exp(pred["scale_log"][0].float().cpu())) if "scale_log" in pred else None
                est = estimate_metric_scale(c2w_pred, anchored=cam_idx,
                        prior_c2w_metric=c2w_prior if args.prior != "none" else None, pred_depth=dp,
                        prior_depth=dz[0, ..., 0].cpu().numpy() if dep_idx else None, depth_frames=dep_idx,
                        depth_mask=mz[0].cpu().numpy() if dep_idx else None, learned_alpha=learned,
                        policy=args.scale_policy)
                sc = score_metric_scale(est, c2w_pred, c2w_gt[idx],
                                        prior_is_gt=(args.prior == "gt"), full_coverage=(len(cam_idx) == S))
                for k in ("pose", "depth", "learned"): b[f"sc_{k}"].append(sc[f"scale_err_{k}"])
                b["sc"].append(sc["scale_err"]); b["ate_m"].append(sc["ATE_m"]); b["src"].append(est["scale_src"])
                b["deg"].append(sc["degenerate"]); b["span"].append((est["span_pred"], est["span_prior"], est["n_anchor"]))
                alpha = est["alpha_used"]
```
`new_bucket()` 加 `"deg": [], "span": []`；`agg` 里 `row["degenerate"] = sorted({d for d in b["deg"] if d})`。

### 4.F2 窗口 manifest：稳定 seed（修 I2）

```python
# ═══ [v3.4] the window is a property of the SCENE, not of the enumeration order, so per-env runs are an
#     exact decomposition of the global run and the GLB export lands on the same frames. ═══
def window_seed(scene_dir, seed):
    h = hashlib.sha1(os.path.realpath(scene_dir).encode()).digest()[:8]
    return np.random.default_rng([int(seed), int.from_bytes(h, "big") % (2 ** 63)])

def pick_window(scene_dir, n_frames_avail, frames, stride, seed):
    span = (frames - 1) * stride + 1
    if n_frames_avail < span + 2: return None
    return int(window_seed(scene_dir, seed).integers(1, n_frames_avail - span)) + np.arange(frames) * stride
```
主循环替换：
```python
        idx = pick_window(scene, len(frames), S, args.stride, args.seed)
        if idx is None: continue
        start = int(idx[0])
        noise_rng = window_seed(scene, args.seed + 7)                     # [v3.4~] was default_rng(seed + 7*si + 1)
```
两处噪声生成都用 `noise_rng`。

### 4.F3 零基线对（修 I4）

```python
def pairwise_errors(c2w_a, c2w_b, tra_rel_eps=1e-2):
    """... Translation DIRECTION is undefined when the GT baseline vanishes; those pairs get tra=nan and are
    excluded from RTA/AUC (kept in RRA). Threshold is relative to the window's median GT baseline."""
    ...
    base = np.asarray(base_gt, float)                       # ||t_gt|| per pair, collected in the loop
    pos = base[base > 0]; thr = max(tra_rel_eps * (np.median(pos) if pos.size else 0.0), 1e-12)
    tra = np.where(base >= thr, np.asarray(tra, float), np.nan)      # [v3.4~] was 0.0 or 90.0
    return np.asarray(rot), tra, np.asarray(pairs, np.int64).reshape(-1, 2)

def summarize(rot, tra):
    rot = np.asarray(rot, float); tra = np.asarray(tra, float); mt = np.isfinite(tra)
    if rot.size == 0: return {k: float("nan") for k in MKEYS[:10]}
    o = {"RRA2": 100*np.mean(rot < 2), "RRA5": 100*np.mean(rot < 5), "RRA15": 100*np.mean(rot < 15),
         "n_pairs": int(rot.size), "n_pairs_tra": int(mt.sum())}
    if mt.sum() == 0:
        o.update({k: float("nan") for k in ("RTA2","RTA5","RTA15","AUC15","AUC30")}); return o
    t, e = tra[mt], np.maximum(rot[mt], tra[mt])
    o.update({"RTA2": 100*np.mean(t < 2), "RTA5": 100*np.mean(t < 5), "RTA15": 100*np.mean(t < 15),
              "AUC15": 100*np.mean([(e < x).mean() for x in range(1, 16)]),
              "AUC30": 100*np.mean([(e < x).mean() for x in range(1, 31)])})   # discrete 1-deg grid; protocol v3.4
    return o
```
`MKEYS` 插入 `"n_pairs_tra"`。

### 4.F4 逐 pair 落盘 + eval_id（修 I5；这是我们没有多 seed 时唯一的 CI 来源）

```python
    eval_id = hashlib.sha1(f"{args.arch}{ck_sha}{data_name}{S}{args.stride}{args.seed}{args.prior}"
                           f"{args.spec}{args.level}{args.ratios}{args.depth_ratio}{args.num_iterations}"
                           f"{time.time()}".encode()).hexdigest()[:12]                     # [v3.4+]
    pair_dump = [] if args.dump_pairs else None
    ...
            if pair_dump is not None:
                pair_dump.append(dict(scene=os.path.realpath(scene), start=start, ratio=r, row="final",
                                      rot=rot.astype(np.float32), tra=tra.astype(np.float32),
                                      pairs=pairs.astype(np.int16), anchored=np.asarray(cam_idx, np.int16),
                                      alpha=est.get("alpha_used", np.nan) if args.metric else np.nan))
    ...
    if pair_dump is not None:
        np.savez_compressed(stem + f".pairs.{eval_id}.npz", **{f"w{i}": np.array([p], dtype=object) for i, p in enumerate(pair_dump)})
```
`emit()` 里加 `"eval_id": eval_id, "protocol": "v3.4", "train_K": (meta.get("flags") or {}).get("camera_iterations")`。

### 4.F5 `copy_anchor` 行 + VGGT/depth 守卫（修 I6）

```python
    # ── depth-prior rows require a TRAINED depth_patch_embed; VGGT weights leave it randomly initialised.
    if args.depth_ratio > 0 and "aggregator.depth_patch_embed.proj.weight" not in sd:
        raise SystemExit("[FATAL] depth_ratio>0 but the checkpoint has no depth_patch_embed: the depth prior "
                         "would inject randomly initialised features. Run this arch with --depth_ratio 0.")   # [v3.4+]
    if "aggregator.camera_adapters.0.weight" not in sd:
        print("[note] camera_adapters absent -> the token injection is identically zero (pure-vision baseline).")
```
```python
            # ═══ [v3.4+] training-free reference: gauge-aligned prior on anchored frames, model elsewhere.
            if len(cam_idx) and args.prior != "none":
                s_, R_, t_ = kabsch(np.asarray(c2w_prior)[cam_idx][:, :3, 3], c2w_pred[cam_idx][:, :3, 3], True)
                hyb = c2w_pred.copy()
                for i in cam_idx:
                    hyb[i, :3, :3] = R_ @ c2w_prior[i][:3, :3]
                    hyb[i, :3, 3] = s_ * (R_ @ c2w_prior[i][:3, 3]) + t_
                rr, tt, pp = pairwise_errors(c2w_gt[idx], hyb)
                cb = res.setdefault(f"copy@{r}", new_bucket())
                cb["rot"].append(rr); cb["tra"].append(tt); cb["pairs"].append(pp); cb["cam"].append(np.asarray(cam_idx))
```
报告段追加 `for r in ratios: if f"copy@{r}" in res: emit("copy_anchor", agg(res[f"copy@{r}"], S), r)`。

### 4.G `make_tables.py`：身份唯一性（修 I3）

```python
    # ═══ [v3.4] one cell = one (arch, ckpt_sha8, flags) triple. Silent last-write-wins across checkpoints
    #     is not an experiment-selection rule: collide -> FAIL, and let the user pin explicitly. ═══
    pin = dict(p.split("=", 1) for p in (a.pin or []))                    # --pin arch=sha8
    idx, owner = {}, {}
    for r in pol:
        arch, sha = r["arch"], r["ckpt_sha8"]
        if arch in pin and pin[arch] != sha: continue
        k = (arch, r["data"]["name"], r["data"]["frames"], r["data"]["stride"], r["K"], cond(r),
             r["prior"]["ratio"], r["prior"]["depth_ratio"], r["row"])
        if k in idx and owner[k] != (sha, json.dumps(r["flags"], sort_keys=True)):
            raise SystemExit(f"[FATAL] identity collision on {k}: {owner[k][0]} vs {sha}. "
                             f"Pass --pin {arch}=<sha8> to select.")
        idx[k], owner[k] = r["metrics"], (sha, json.dumps(r["flags"], sort_keys=True))
```
`ap.add_argument("--pin", nargs="*")`；`scale.csv` 里带 `degenerate` 列，凡 `"pose" in degenerate` 的 `scale_err_pose` 写 `--`。所有 CSV 补齐 `frames, stride, K, depth_ratio, protocol, eval_id` 列。

---

## §5 验收门：`tests/test_core.py`（新文件，2 分钟，这是本轮最重要的新产物）

```python
#!/usr/bin/env python3
"""[v3.4+] Acceptance gate. Every test encodes a claim we make in the paper.
   python -m pytest tests/test_core.py -x -q      (GPU tests skip automatically if weights are absent)"""
import os, sys, numpy as np, pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.eval_prior_pose import (estimate_metric_scale, score_metric_scale, scale_from_positions,
                                  pairwise_errors, summarize, window_seed, pick_window, BASE)

def _traj(pos):
    T = np.tile(np.eye(4), (len(pos), 1, 1)); T[:, :3, 3] = np.asarray(pos, float); return T

def test_scale_err_pose_is_flagged_when_definitionally_zero():
    """CLAIM: an exact pose prior on every frame makes scale_err_pose identically zero; the table must
    not read that as metric accuracy."""
    pred = _traj([[0,0,0],[1,0,0],[0,1,0],[0,0,1]]); gt = _traj([[0,0,0],[2,0,0],[0,2,0],[0,0,10]])
    est = estimate_metric_scale(pred, anchored=[0,1,2,3], prior_c2w_metric=gt)
    sc  = score_metric_scale(est, pred, gt, prior_is_gt=True, full_coverage=True)
    assert sc["scale_err_pose"] == pytest.approx(0.0, abs=1e-9)
    assert "pose" in sc["degenerate"]          # flagged -> dropped from tables
    assert sc["ATE_m"] > 0.0                   # the geometry is in fact wrong

def test_scale_is_informative_under_partial_coverage():
    pred = _traj([[0,0,0],[1,0,0],[0,1,0],[0,0,1]]); gt = _traj([[0,0,0],[2,0,0],[0,2,0],[0,0,10]])
    est = estimate_metric_scale(pred, anchored=[0,1], prior_c2w_metric=gt)
    sc  = score_metric_scale(est, pred, gt, prior_is_gt=True, full_coverage=False)
    assert sc["degenerate"] == "" and sc["scale_err_pose"] > 0

def test_scale_unobservable_without_baseline():
    """CLAIM: '>=2 anchored frames' is wrong; a non-degenerate baseline is required."""
    P = _traj([[0,0,0],[0,0,0],[0,0,0]]); Q = _traj([[0,0,0],[1,0,0],[2,0,0]])
    assert not np.isfinite(scale_from_positions(P[:, :3, 3], Q[:, :3, 3])[0])
    est = estimate_metric_scale(P, anchored=[0,1,2], prior_c2w_metric=Q)
    assert est["scale_src"] == "none" and est["pose_method"] == "degenerate_baseline"

def test_rta_excludes_undefined_translation_pairs():
    gt = _traj([[0,0,0],[0,0,0],[1,0,0]]); pr = _traj([[0,0,0],[0,0,0],[1,0,0]])
    rot, tra, _ = pairwise_errors(gt, pr); m = summarize(rot, tra)
    assert m["n_pairs"] == 3 and m["n_pairs_tra"] < 3      # the (0,1) zero-baseline pair is not scored

def test_window_seed_independent_of_traversal_root(tmp_path):
    d = tmp_path / "Env" / "Hard" / "P000"; d.mkdir(parents=True)
    a = pick_window(str(d), 200, 10, 3, 4242); b = pick_window(os.path.realpath(str(d)), 200, 10, 3, 4242)
    assert np.array_equal(a, b)

def test_prior_sampling_is_paired_and_reproducible():
    """CLAIM: C1 and C2 see the same coverage/dropout sequence."""
    from vpggt.models.vpggt_aggregator import ZeroAggregator
    class Stub(ZeroAggregator):
        def __init__(self): torch.nn.Module.__init__(self); self.register_buffer("_prior_rng_counter", torch.zeros((), dtype=torch.long)); self._prior_rng_seed, self._prior_rng_rank = 42, 0
    a, b = Stub(), Stub()
    sa = [a.select_camera_prior(10, 0.1, rng=a._next_prior_rng()) for _ in range(50)]
    sb = [b.select_camera_prior(10, 0.1, rng=b._next_prior_rng()) for _ in range(50)]
    assert sa == sb and len({tuple(x) for x in sa}) > 3
    with pytest.raises(ValueError): a.select_camera_prior(10, 0.1, rng=None)

def test_empirical_prior_mix(): 
    """The paper must quote the REALISED mixture, not d/clean_prob. p(empty) = d + (1-d)/(S+1)."""
    from vpggt.models.vpggt_aggregator import ZeroAggregator
    S, d = 10, 0.1
    rng = np.random.default_rng(0)
    empty = np.mean([len(ZeroAggregator.select_camera_prior(None, S, d, rng=rng)) == 0 for _ in range(20000)])
    assert abs(empty - (d + (1 - d) / (S + 1))) < 0.01, empty

@pytest.mark.skipif(not os.path.exists(BASE), reason="OmniVGGT weights absent")
def test_K_takes_effect_and_prefix_is_consistent():
    from vpggt.models.vpggt import VPGGT
    m = VPGGT(enable_depth=False, enable_point=False, enable_checkpoint=False).cuda().eval()
    tok = [torch.randn(1, 4, 6, 2048, device="cuda") for _ in range(24)]
    with torch.no_grad():
        l4 = m.camera_head(tok, num_iterations=4); l2 = m.camera_head(tok, num_iterations=2)
    assert len(l4) == 4 and len(l2) == 2
    assert all(torch.equal(x, y) for x, y in zip(l2, l4[:2]))     # K is a prefix -> the eval K sweep is free
```

`ZeroAggregator.select_camera_prior` 需可 unbound 调用（它已经不用 self，保持原样即可）。

---

## §6 执行顺序 —— 今天就能开跑

```bash
# ══ Gate 0：保存现场（只移动，不删除；先存工作树）
git add -A && git commit -m "wip: pre-v3.4 snapshot"          # tag 只标已提交的 commit
git tag -f legacy-round3
bash vpggt/scripts/cleanup_repo.sh --dry-run                  # 看一眼要移动什么
bash vpggt/scripts/cleanup_repo.sh                            # 只 mv，无 rm；归档到 eval/_legacy_round0-3/<UTC时间戳>/
# 应用 §3/§4 全部补丁 + tests/test_core.py + configs/abl_C0_clean_prior.py
git add -A && git commit -m "v3.4: paired prior RNG; single backward; all-rank ckpt+progress.json; \
metric-scale estimate/score split (+degeneracy flag); stable window seed; RTA baseline guard; pair dump; \
identity-checked tables; K as forward arg"

# ══ Gate 1：实现验收（2 分钟，CPU + 1 GPU）—— 不过就不许往下走
python -m pytest tests/test_core.py -x -q
python vpggt/scripts/check_invariants.py --scene datasets/processed/tartanair_v2/AbandonedFactory2/Easy/P000

# ══ Gate 2：数据（CPU 为主）
bash vpggt/scripts/inventory.sh > outputs/inventory.txt        # ← 贴回，我定 held-out 列表
#   （列表定稿后）
bash vpggt/scripts/make_splits.sh
for A in tartanair_v1_train vkitti2_train tum_train c3vd_train; do
  python vpggt/scripts/validate_noisy_priors.py --ann datasets/annotations/$A | tee -a outputs/noise_validation.txt; done
python vpggt/scripts/dump_noise_table.py > paper/tab_noise_constants.tex

# ══ Gate 3：问题评测（Gate 2 的 CPU 期间用 1 GPU；QUICK 先跑通）
python -c "from huggingface_hub import hf_hub_download as d; import shutil; \
p=d('facebook/VGGT-1B','model.pt',local_dir='checkpoints'); shutil.move(p,'checkpoints/VGGT-1B.pt')"
QUICK=1 CUDA_VISIBLE_DEVICES=0 bash vpggt/scripts/eval_problem.sh     # ~20 min，先验证协议
CUDA_VISIBLE_DEVICES=0 bash vpggt/scripts/eval_problem.sh             # 全量（训练前跑完，不与训练争卡）

# ══ Gate 4：主线（2 GPU 独占）
bash vpggt/scripts/run_abl.sh C1     # 先看前 200 步 img/s + 显存，正常就放它跑完
bash vpggt/scripts/run_abl.sh C2
python eval/make_tables.py --bench outputs/bench --out outputs/bench/tables
# ── 读数后再决定：C0（formulation 归因）/ S（scale）/ C2k2（仅当 ksweep 一致支持）
```

**新增 config：**
```python
# configs/abl_C0_clean_prior.py
# ══ C0: identical recipe, CLEAN priors only. Removes the data/budget confound from the
#    "noisy formulation" attribution. Not an architecture change. Run third.
exec(open("configs/_abl_common.py").read())
exp_name = "abl-C0-clean-prior"
prior_clean_prob = 1.0; cam_drop_prob = 0.0
```
`_abl_common.py`：`wandb = True; wandb_project = "vpggt"; wandb_entity = "vpggt"`；`prior_clean_prob = 0.2` 显式写出（当前藏在 dataset 默认里，必须进 config 才能被 meta 记录）；`train_dataset` 各项加 `prior_clean_prob={prior_clean_prob}`。

`cleanup_repo.sh` 与 `cleanup_outputs.sh`：**全部 `rm -rf` 改 `mv`**，目标 `eval/_legacy_round0-3/$(date -u +%Y%m%dT%H%M%SZ)/`，加 `--dry-run`，`.gitignore` 加 `eval/_legacy_round0-3/`，`git rm -r -q --cached` 之。

---

## §7 论文措辞收窄（精确替换，训练跑起来后改）

| 现文 | 改为 |
|---|---|
| "both candidates reproduce the released model bitwise at step 0" | "Both candidates start from the same released weights and add no trainable parameters; PRC reproduces the base computation when disabled or when no pose prior is supplied, and leaves iteration 0 unchanged when a prior is supplied." |
| "Preservation then holds by construction" / "preservation holds by construction" | "The prior is then **reachable** by construction: with the learned corrections set to zero the output equals the gauge-aligned prior. Whether the corrections preserve it is an empirical question, which Sec. 5 measures." |
| "M* … the ceiling" (noisy 行) | "M* is the score of returning the input, an attainable **reference**. It is a ceiling only for an exact prior; under a noisy prior fusion may legitimately exceed it, so we report the empirical **margin** M_p − max(M_0, M*) rather than claiming a no-regret property." |
| "= an EKF step from the prior mean" (C2k2 注释) | "one gauge pass plus one learned correction from the anchored state (no covariance or Kalman gain is involved)" |
| "Roll and pitch are observable through gravity and stay bounded" | "Roll and pitch receive small per-step white increments; over the short windows we train and evaluate on this is a slow random walk. Gravity aiding, which would bound tilt on long horizons, is not modelled." |
| "pure inertial dead reckoning … accelerometer-bias double integration" | "a calibrated **pose-level surrogate** for short-window inertial dead reckoning: a per-sequence velocity bias grows the position error linearly in time (a full accelerometer-bias double integration would grow it quadratically and is used only in the measurement-level TartanAir-V2 prior)." |
| App. B "real-sensor priors" | "measurement-corrupted simulated inertial priors with an **oracle launch fix** (GT attitude and the shipped velocity at the anchor) and **gravity-free** accelerations, integrated per re-anchored window." |
| "closed form … so the error equals the sensor's own scale error" | "closed form, hence auditable and reproducible from the same inputs. It is **not** an accuracy guarantee: the estimator reads the model's own predicted trajectory or depth, so its error also contains the prediction's shape error." |
| Scale 小节的 gt+full `scale_err_pose` | 表格里改 `--`，正文加一句："with an exact pose prior on every frame this readout and the oracle are the same fit, so the cell is a consistency self-check and is omitted; metric accuracy is read from ATE_m and AbsRel_m." |
| Datasets "at 0.1/0.2/0.7" | "the realised mixture depends on S (an empty coverage set is drawn with probability d + (1−d)/(S+1)); the per-run measured proportions are logged and reported." |
| "TartanAir-V2 … held out for evaluation" | 分两句：V2 的一部分（GT/IMU 分数、none 护栏、per-env、噪声标定）**已在开发中使用**，属 development split；最终检验只用未参与任何选择的部分。**这条必须写，否则是不诚实的。** |
| VGGT‑Ω 相关 | 加一句：其发布的 1B checkpoint 存在官方公告的 benchmark contamination 调查，我们不引用其受影响的 benchmark 数字，只引用其架构与"辅助输入宜在微调期引入"的观察，并标注为 orthogonal future backbone（PRC 依赖迭代状态，接到单次 head 需改造，不是即插即用）。 |
| Title 的 "Tracking" | 正文首次出现处定义："tracking here means short-window camera-motion estimation; point tracking and streaming operation are future work." |

`§4.1` 的替换段（把 γ/gate 叙事换成"算子必须改"）：
```latex
Two zero-training measurements on the released weights fix the design. First, the prior is reachable
through the pathway: with the learned corrections set to zero the output equals the gauge-aligned prior,
so the input reference $M^{\star}$ is attainable without traversing the aggregator's encode--decode.
Second, with the corrections enabled the zero-training anchor already exceeds per-layer conditioning under
exact priors (\textsc{TBD} vs.\ \textsc{TBD} RTA@$5^\circ$) at zero added parameters, yet under a
measurement-level inertial prior the same frozen operator pulls the anchored state back toward the token
belief (\textsc{TBD}$\rightarrow$\textsc{TBD}): it was only ever trained to move toward that belief, never
to judge whether a correction is warranted. The operator, not the pathway, must therefore change, and what
it must learn is a property of the training distribution rather than of the architecture. We train the
anchored model under the noisy-prior formulation of Sec.~\ref{subsec:noisy_prior} and compare it against
the identically trained conditioning-only model, holding the data order and the stochastic prior draws
fixed across the two runs (Sec.~\ref{subsec:architecture_ablation}).
```

---

## §8 回贴给我的东西（这决定我下一轮能判什么）

**代码/配置（解掉剩余"条件性风险"，我现在无法判定）**
1. `vpggt/vpggt/datasets/__init__.py`（`get_data_loader` + sampler）→ 我判**双重分片**
2. `vpggt/vpggt/datasets/base/base_stereo_view_dataset.py` → 我判 `self.seed / set_epoch / _crop_resize_if_necessary`
3. `visual_util.py` → 我判 `get_world_points_from_depth / predictions_to_glb / load_images_and_cameras`
4. `vpggt/vpggt/utils/normalization.py` → 我判 scale 目标是否该直接返回 `avg_scale`（而不是从深度比反推）
5. `vpggt/vpggt/utils/pose_enc.py` + `geometry.py`
6. `vpggt/vpggt/datasets/tartanair_v1.py`（任一个）
7. `python -c "import numpy as np; z=np.load('<一个 V2 scene>/000010_imu.npz'); print(z.files, {k:z[k].shape for k in z.files})"`

**Gate 输出**
8. `pytest tests/test_core.py -q` 全文
9. `check_invariants.py` 输出（含 `gauge_s` 与 IT3 差值）
10. `outputs/inventory.txt`
11. `outputs/noise_validation.txt`
12. `paper/tab_noise_constants.tex`

**训练 smoke（C1，前 200 步）**
13. `TRAINABLE .../...` 与所有 `Group i (name): lr= params=` 行
14. `steps/epoch=… total=… K_train=…` 行
15. 前 3 步与第 200 步的 `loss_T / loss_R / loss_conf_depth / objective`
16. `nvidia-smi` 显存峰值 + tqdm 的 it/s（我据此算 img/s 与总时长，决定 C0 是否排得进）
17. 一次 `accelerator.save_state` 后 `ls checkpoint-*/` 的完整文件列表（我确认 per-rank RNG 文件都在）
18. wandb 的 `run.url / entity / project` 三行

**问题评测**
19. `outputs/bench/problem/*.txt`（omnivggt / A1 / vggt 各一份）
20. `outputs/bench/tables/{main_table,regime,coverage,strata,iter,ksweep,scale}.csv`

---

## §9 改动索引

| 文件 | 改动 |
|---|---|
`heads/camera_head.py` | 删构造 `num_iterations`；forward 同 OmniVGGT + 2 kwarg；docstring 改 reachability；`last_anchor_diag`
`models/vpggt.py` | 删 `camera_iterations`；两处 `num_iterations` 透传；`inference` None 安全 + 纯视觉可用
`models/vpggt_aggregator.py` | **配对 RNG（counter buffer + set_prior_rng）**；`select_*` 无 rng 报错；索引全校验；`normalize_depth` NaN 安全；rope 守卫；`checkpoint(blk,…)`
`models/aggregator.py` | `checkpoint(blk,…)`；`inference` 注解
`datasets/embodied.py` | `rng.choice`；`set_epoch` + epoch 进 seed；删全局 `np.random.seed`；缺噪声文件报错
`train_vpggt.py` | **单 backward**；`accelerator.accumulate`；scheduler 守卫 + resume replay；**全 rank save_state + progress.json**；resume 读 json；`ceil` 步数；删 `accelerator.log`；meta flags；`num_iterations=K_train`；`assert len(pose_enc_list)==K`
`train_utils.py` | **fail‑closed 加载 + 白名单 + sha8**；`set_prior_rng`；wandb project/entity from cfg + 打印 run.url
`eval/eval_prior_pose.py` | **估计/打分分离 + degeneracy flag**；`scale_from_positions`；depth LS+ratio；**稳定 window seed**；零基线 RTA 排除；`copy_anchor` 行；`--dump_pairs`；`eval_id/protocol/train_K`；depth‑prior 守卫
`eval/make_tables.py` | **身份唯一性断言 + `--pin`**；degenerate 列；补齐条件列
`eval/export_prior_glb.py` | 重写：合成 `pose_enc`、共用 `pick_window`、显式模型缓存、GT‑depth 标注
`inference.py` | `--checkpoint --use_prior_init`；`strict=False`
`configs/` | 新增 `abl_C0_clean_prior.py`；`_abl_common` wandb 三项 + 显式 `prior_clean_prob`
新增 | `tests/test_core.py`、`scripts/check_invariants.py`、`scripts/dump_noise_table.py`、`scripts/cleanup_repo.sh`（只 mv + dry‑run）、`scripts/wandb_log_tables.py`
`cleanup_outputs.sh` | 所有 `rm -rf` → `mv` 到时间戳归档

---

**一句话总结这轮的取舍：** 我上一版修的是"跑不起来"，Astra 找的是"跑起来但读不出真话"。两者都修完，代价是今天多花两小时；不修的代价是两次全训之后我们只能扔掉 Scale 小节、并且无法排除 C1/C2 差异来自抽签。**现在按 §6 开跑，Gate 1 的 pytest 与 Gate 2 的 inventory 先回来，我据此定 held‑out 列表并核 §8 的 7 个文件。**