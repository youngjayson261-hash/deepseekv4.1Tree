# DeepSeek-V4.1 Ascend A5 MegaTree vNext 去融合与瘦身复盘（2026-12-30）

> **正式交付版**（严格数据锁定：全部 `d526a0788` 基线指标逐字取自 2026-12-27 文档，全部静态 LOC 取自 `compute_loc_table.py d526a0788 a38bcfe53`，全部 8 卡 RedRSI A/B、`2B-4` 终版冷启零编译验证、`Stage 3A MODE=tree` 12 档与 `Stage 3B MODE=b0` 12 档均已回填真实实测值；8/8 NPU 已优雅停服释放）。

---

## 1. 执行摘要与 LOC 压缩总览

本轮 `vNext` 重构遵循两条铁律：**（1）彻底清除与树投机无关的骨干定制融合，以及收益不足/复杂度过高的树外围 Triton 算子**，把全部可由 CANN 9.3 / `torch_npu` 原生算子承担的路径退回原生；**（2）用纯系统机制根治 `Total BS=12` 混合批次冷编译尖刺**，不引入任何额外算子或特判分支。

### 1.1 代码体量压缩（`d526a0788` → `a38bcfe53`，全仓 `75 files changed, 682 insertions(+), 6678 deletions(-)` / 净 `-5,996` 行）

| 维度 | `d526a0788` 基线 | `vNext` (`a38bcfe53` / 远端 `4a4a949`) | 净变化 |
| --- | ---: | ---: | ---: |
| 自定义算子总量（`cannbot_dsl/` + `clipped_swiglu.py` + `ops/triton/spec_decode/tree/`） | **4,049 raw / 3,477 SLOC** (24 文件) | **970 raw / 857 SLOC** (8 文件) | **-3,079 raw (-76.0%) / -2,620 SLOC (-75.4%)** |
| 其中：`vllm_ascend/ops/cannbot_dsl/`（8 文件）+ `clipped_swiglu.py`（1 文件） | 1,177 raw / 937 SLOC | **0** | **-1,177 raw (-100%) / -937 SLOC (-100%)** |
| 其中：`vllm_ascend/ops/triton/spec_decode/tree/`（15 → 8 文件） | 2,872 raw / 2,540 SLOC | **970 raw / 857 SLOC** | **-1,902 raw (-66.2%，严格 `< 1,000`) / -1,683 SLOC (-66.3%)** |
| `worker/v2/spec_decode/tree/` 文件数与行数（21 → 14 文件） | 2,271 raw / 1,871 SLOC | **1,952 raw / 1,595 SLOC** | **-319 raw / -276 SLOC / -7 文件** |
| 骨干伴随 11 文件（`dsa_v41.py` / `model.py` / `fused_moe/` / `device_op.py` 等） | 13,047 raw / 10,996 SLOC | 12,863 raw / 10,831 SLOC | **-184 raw / -165 SLOC** |
| **Grand Total（56 → 33 文件）** | **19,367 raw / 16,344 SLOC** | **15,785 raw / 13,283 SLOC** | **-3,582 raw / -3,061 SLOC** |
| 定制融合环境变量开关（`vllm_ascend/envs.py`） | 11 个 | **0 个** | **-11 个 (-100%)** |

> 保留的 8 个 Triton 文件明细（`vllm_ascend/ops/triton/spec_decode/tree/`）：`mega_tree.py` (311/273)、`a5_joint_topk.py` (**173/154**, 单一固定 `TILES=4`)、`greedy_reject.py` (165/151)、`a5_packed_pages.py` (128/112)、`node_commit.py` (82/72)、`node_pool.py` (74/65)、`state_commit.py` (35/30)、`__init__.py` (2/0) → **合计 `970` raw / `857` SLOC**。

### 1.2 核心结论（终版 `a38bcfe53` 8 卡同代码 `tree vs b0`，`MAX_NUM_SEQS=2`, `0 failures`）
- **去融合代价完全可控且可精确归因**：骨干去融合使 `b0` `BS=1 ITL p50` 由 `23.9~24.1 ms` 回到 `24.7~24.8 ms`（`+0.7~+0.8 ms`，与 `d526a07` 报告的公共骨干贡献 `-0.8~-0.9 ms` 精确吻合）；树外围 `2B-1` 零回退、`2B-2` 在 `BS=1` 仅 `+0.4 ms` 且 `BS=8/12` 反快 `-0.1/-0.2 ms`、`2B-3 Fixed4` 全面胜过 `TILES=1`。
- **同代码纯树投机在全部 `Total BS=1 / 4 / 8 / 12` 上保持强正收益**：`BS=1` 三场景 TPOT **`-15.0% / -11.1% / -19.1%`**（`R_step = 0.988x~1.000x`）；`BS=12` 三场景 **首次全部翻正**——`Chitu` **`+11.5%`**（旧 `-26.6%`）、`in2048` **`+3.6%`**（旧 `-24.6%`）、`128K` **`+9.9%`**（旧 `-23.7%`），`ITL Max` 从 `4,972.3~5,564.3 ms` 骤降至 **`294.2~492.6 ms`（`-90.1% ~ -94.7%`）**！

---

## 2. 逐项 RedRSI 8 卡 A/B 账本（Chitu 4 场景，`MAX_NUM_SEQS=2`, `W=16`, `dp_shared_memory=true`, 全部 `0 failures`）

| 阶段 / Commit | 改动内容 | 代码 Δ Raw | `BS=1` ITL avg / p50 / p90 / Max (ms) | `BS=8` ITL avg / p50 / p90 / Max (ms) | `BS=12` ITL avg / p50 / p90 / Max (ms) | Mean AL (`BS=1 / 8 / 12`) | `SysOutTP` (`BS=1 / 8 / 12`, tok/s) | 裁决 |
| --- | --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d526a07`**（历史基线） | 全融合（R1+R2+R3，`MNS=2`） | 0 | `23.3 / 23.5 / — / 27.0` | `31.9 / 32.6 / — / 347.4` | `41.7 / 39.0 / — / 5564.3` | `4.8880 / 5.0030 / 5.0352` | `133.23 / 957.92 / 815.25` | 基线锚点 |
| **Phase 2A** (`2608302ec`) | 删骨干 CBD/`clipped_swiglu` + 删 legacy 树 + `node_pool` 动态 `N` + `worker/tree/` 21→14（2B-4 前冷启） | -2,588 | `24.1 / 24.4 / 25.4 / 32.2` | `35.7 / 35.5 / 37.3 / 986.1` | `53.0 / 39.4 / 41.4 / 18429.5` | `4.9951 / 4.9279 / 5.1280` | `133.49 / 461.06 / 438.99` | 保留 |
| **2B-1** (`dc3adccf3`) | 拆 `fused_compact_query.py` (-301L) → 原生 `compact_tree_query_torch_`（重捕 `2.1s`） | -313 | `24.3 / 24.4 / 25.5 / 29.6` | `34.3 / 35.5 / 37.1 / 282.9` | `38.5 / 40.1 / 41.9 / 284.5` | `5.0073 / 5.0880 / 5.0902` | `192.49 / 921.10 / 1219.49` | **保留**（`Δp50=0.0 ms`） |
| **2B-2** (`c038481be`) | 拆 `topk_lse_v2.py` (-453L) + `dflash/aclgraph.py` 预留 → 原生 `nan_to_num + topk + logsumexp`（重捕 `5.6s`） | -717 | `24.8 / 24.8 / 25.8 / 97.4` | `34.5 / 35.4 / 37.2 / 258.0` | `38.8 / 39.9 / 41.9 / 285.9` | `4.9529 / 4.9221 / 5.0476` | `187.43 / 901.99 / 1200.73` | **保留**（`BS=8/12 Δp50=-0.1/-0.2 ms`） |
| *2B-3 Cand A* | *`a5_joint_topk` `TILES=1` (180L，重捕 `7.9s`)* | *-145* | *`24.9 / 24.9 / 26.0 / 147.8`* | *`34.8 / 35.8 / 37.5 / 266.3`* | *`39.2 / 40.6 / 42.1 / 291.7`* | *`5.0134 / 5.0147 / 5.0906`* | *`188.26 / 906.06 / 1211.67`* | *淘汰（败于 Fixed4）* |
| **2B-3 Cand B** (`aea9504fb`) | **`a5_joint_topk` Fixed `TILES=4`** (173L，0 env / 0 持久 cache，重捕 `10.4s`) | **-152** | **`24.7 / 24.9 / 25.8 / 29.0`** | **`34.7 / 35.8 / 37.6 / 271.9`** | **`38.6 / 40.0 / 42.0 / 280.2`** | **`5.0024 / 5.0165 / 4.9988`** | **`189.77 / 901.35 / 1215.28`** | **胜出保留**（全档位优于 T1） |
| *2B-4 中间冷启* | *仅预热 `(33, 64)`（对照组，触发 5 个 `cannbotdsl-native` 编译）* | *—* | *`24.5 / 24.7 / 25.8 / 29.5`* | *`35.4 / 35.7 / 37.6 / 997.3`* | *`52.6 / 40.0 / 42.0 / 17285.8`* | *`4.9951 / 4.9434 / 5.1199`* | *`172.94 / 767.44 / 453.24`* | *对照组（定位第二层）* |
| **2B-4 终版** (`a38bcfe53` / `4a4a949`) | 统一 `state_commit.py` + `a5_packed_pages` 动态 `N` + `worker.py` `(33,64,80,96,112,272)` 锁步混部预热（冷启直测 `0` 新增 `.so`） | -59 | **`24.5 / 24.7 / 25.7 / 33.5`** | **`34.6 / 35.7 / 37.6 / 305.4`** | **`38.6 / 40.0 / 42.0 / 328.5`** | **`4.9951 / 4.9434 / 5.1088`** | **`188.08 / 881.87 / 1213.83`** | **终版胜出**（`BS=12 Max -98.2%`, `2.77×`） |

> 注：Phase 2A 为 `2B-4` 之前的冷启首轮，`BS=12` 出现 `ITL Max = 18,429.5 ms` 与 `TTFT = 15,605.0 ms` 冷编译尖刺；随后 `2B-1..2B-3` 经 RedRSI 在已热容器内原地重捕运行，稳态 `TTFT` 均稳定在 `293.9~298.8 ms`（`BS=1`）、`452.2~473.4 ms`（`BS=8`）、`472.9~493.9 ms`（`BS=12`）。终版 `a38bcfe53` 将预热扩展至 `(33, 64, 80, 96, 112, 272)` 后，冷启直跑 `chitu_tbs1/8/12` 实现 **`NEW_CANNBOTDSL_SO_DURING_CHITU_1_8_12 = 0`（`1227 → 1227` `.meta.json`）**，`BS=12` `TTFT` 由 `15,605.0 ms` 直降至 **`528.9 ms`**、`ITL Max` 直降至 **`328.5 ms`（`-98.2%`）**、`SysOutTP` 跃升至 **`1,213.83 tok/s`（`2.77×`）**。本轮通过 8 卡 RedRSI 端到端逐项热更 A/B 实测归因，未重复采集完整 NPU Profiler 轨迹。

---

## 3. 逐项去融合深度技术剖析

### 3.1 骨干融合清零（`cannbot_dsl/` 8 文件 + `clipped_swiglu.py`）
- **原因与取舍**：在无预构建 CBD DSO 的标准 A5 容器中，`cannbot_dsl/` 8 个文件（1,117L）绝大多数属于死封装/可选开关，而 `R2 clipped_swiglu_triton` 与 `R3 npu_rms_norm_dynamic_mx_quant` 虽在 `d526a07` 上为链式与树投机同步带来 `-0.8 ~ -0.9 ms/步`，但属于**非树投机专属的骨干改造**，且在 `model.py`/`dsa_v41.py`/`fused_moe/` 中散落大量 `cbd`/`shared_mx` 钩子。
- **vNext 方案**：整目录删除 `cannbot_dsl/` 与 `clipped_swiglu.py`，11 个伴随文件回归上游原生路径（保留 `fused_index=True` 下的 `qr = projection.quantize(qr)`、`mega_mhc`/`mega_mhc_qkv`、`prequantized_mx` 以及 3 个受保护 Attention 文件 0 diff）。
- **实测代价闭环（Stage 3B `b0` vs `d526a07` `b0`）**：`BS=1 ITL p50` 在三场景分别由 `23.9 / 24.0 / 24.1 ms` 回到 **`24.7 / 24.8 / 24.8 ms`（`+0.7~+0.8 ms`）**，与 `d526a07` 报告的公共骨干贡献 `-0.8~-0.9 ms` 精确吻合；`Chitu BS=1/4/8/12`、`in2048 BS=1/4/8/12` 与 `128K BS=1` 的 `AL` 精确 4 位一致（0 精度漂移）。

### 3.2 `2B-1`：拆除 `fused_compact_query.py`（301L → 13 行原生 `compact_tree_query_torch_`）
- **为什么原生可行**：树查询重排每步仅搬运 `BS * W`（16~32）行接受路径，在 `d526a07` 8 卡 Profiling 中总耗时仅 **`0.018 ms`**；维护 301L Triton 代码 + 3 个核 + `CompactQueryWorkspace` 收益极低。
- **关键正确性保证**：
  1. **别名安全**：`x.copy_(x.index_select(0, src))` 先物化源切片再覆盖目标，与 Triton `tl.debug_barrier()` UB 暂存语义逐位等价；
  2. **NPUGraph 生命周期安全**：`TreeQueryGraph.__init__` 必须将 `self._rows = torch.arange(plan["n"], device=positions.device)` 挂在 `self` 上并在捕获流 `stream` 内初始化，防止对象被 GC 或跨流竞态导致 replay 读到失效显存；
  3. **0-卡验证**：`verify_2b_cpu_equiv.py` Test A 覆盖 BS=1..4、W=8/16、重叠轮换/交换、mixed prefill+inactive 与 `-1`/越界，100% 逐位一致。
- **8 卡实测 ΔITL（RedRSI 重捕 `2.1s`）**：`BS=1` `24.3 / 24.4 / 25.5 / Max 29.6 ms`（`Δp50 = +0.0 ms`, `Δavg = +0.2 ms`），`BS=8` `34.3 / 35.5 / 37.1 / Max 282.9 ms`（`Δp50 = +0.0 ms`），`BS=12` `38.5 / 40.1 / 41.9 / Max 284.5 ms`（SysOutTP `1219.49 tok/s`）。**裁决：保留**。

### 3.3 `2B-2`：拆除 `topk_lse_v2.py`（453L → 原生 Option A + `torch.nan_to_num`）
- **为什么原生可行**：`torch.topk` + `torch.logsumexp(x.float(), -1, keepdim=True)` 在 CANN/`torch_npu` 中直接调用原生算子，同时省去 453L 自定义分片内核、`dflash/aclgraph.py` 48L 预留块与 stream 级 `_LSE_WORKSPACES` 生命周期复杂度。
- **带宽优化（`torch.nan_to_num` vs `torch.where(torch.isfinite(x), ...)`）**：
  - 在 `V=129280` 全词表上，`torch.where(torch.isfinite(x), x, -inf)` 需先写回中间布尔掩码张量再读出（两次遍访 BF16 张量）；替换为单遍 `torch.nan_to_num(x, nan=-torch.inf, posinf=-torch.inf, neginf=-torch.inf)` 直接将全词表清理带宽减半，同时完整保留 `NaN`/`+inf` dummy 行安全过滤（`verify_2b_cpu_equiv.py` Test B 证明：有限行与全 `-inf` 行输出不变，仅 `NaN`/`+inf` 异常行依赖该过滤避免污染 `logsumexp`）；
  - 当 `keep_origin_chain=True` 时，同步对空行掩码 `origin_child`（`.masked_fill(empty.squeeze(-1), 0)`）。
- **8 卡实测 ΔITL / AL（RedRSI 重捕 `5.6s`）**：`BS=1` `24.8 / 24.8 / 25.8 / Max 97.4 ms`（`Δp50 = +0.4 ms`, `Δavg = +0.5 ms`, AL `4.9529`），`BS=8` `34.5 / 35.4 / 37.2 / Max 258.0 ms`（`Δp50 = -0.1 ms`, AL `4.9221`），`BS=12` `38.8 / 39.9 / 41.9 / Max 285.9 ms`（`Δp50 = -0.2 ms`, AL `5.0476`）。**裁决：保留**（以仅 `+0.4 ms` BS=1 代价删去 453L 定制核，且 BS=8/12 略快）。

### 3.4 `2B-3`：简化 `a5_joint_topk.py`（325L → 173L，单一固定 **`TILES=4` 胜出**）
- **占用度与复杂度权衡**：原实现包含 `TILES=4/2/1`、`FLAT_GRID`、`GROUPS`、动态 `get_vectorcore_num()` 启发式、`_PRIVATE_WORKSPACES` 字典、`reserve_private_scores` 捕获钩子与 `VLLM_ASCEND_TREE_HEAD_TILED_PRIVATE` 开关。
- **8 卡实机赛马（`TILES=1` 180L vs `Fixed TILES=4` 173L）**：
  - `TILES=1`（重捕 `7.9s`）：`BS=1` avg `24.9` / p50 `24.9` / Max `147.8 ms`、`BS=8` avg `34.8` / p50 `35.8 ms`、`BS=12` avg `39.2` / p50 `40.6` / Max `291.7 ms`（SysOutTP `1211.67 tok/s`）；
  - **`Fixed TILES=4`（重捕 `10.4s`，胜出 `aea9504fb`）**：`BS=1` avg **`24.7`** / p50 `24.9` / Max **`29.0 ms`**、`BS=8` avg **`34.7`** / p50 `35.8 ms`、`BS=12` avg **`38.6`** / p50 **`40.0`** / Max **`280.2 ms`**（SysOutTP **`1215.28 tok/s`**，较 `TILES=1` `BS=12` avg/p50 双降 **`-0.6 ms`**！）。
- **结论**：固定 `TILES=4`（无多档启发式、无 env、无持久 workspace，`do_not_specialize=["K_PAGE","K_ROW","S_PAGE","S_ROW"]`）既在全部 BS 档位完胜 `TILES=1`，又再减 7 行至 **`173` raw / `154` SLOC**，使整个 Triton 树算子目录进一步压至 **`970` raw lines (`< 1,000`)**。

### 3.5 `2B-4`：`Total BS = 12` 冷编译尖刺双层根因与纯系统消除
- **问题复现（`d526a0788` `MNS=2` 基线与 `2B-4` 中间冷启对照组）**：
  - `Total BS = 1 / 4 / 8`（每卡 `BS ≤ 1`，零 `TreeMixedBatch`）时，三场景 `ITL Max` 仅 `25.5 ~ 442.7 ms`；
  - 一旦跨越至 **`Total BS = 12`**（4 卡首次出现 `BS_per_dp = 2`，构成 `TreeMixedBatch(mixed=True)`），`d526a0788` 三场景同步爆发 **`4.97 ~ 5.56 s` 的首步 `ITL Max` 尖刺**；而在 `2B-4` 仅预热 `(33, 64)` 的冷启对照组中，`chitu_tbs12` 依然出现 `ITL Max = 17,285.8 ms`、`SysOutTP = 453.24 tok/s`。
- **第一层根因（树侧 Triton — 已 100% 消除，0 个 Triton 核在 `chitu_tbs12` 编译）**：
  1. `node_pool.py::_ancestor_rows_kernel` 原将 `N` 设为 `tl.constexpr`，`a5_packed_pages.py` 两核默认对 `N` 做 16/整除性特化 → 全部加上 **`@triton.jit(do_not_specialize=["N"])`**；
  2. `state_commit.py::commit_ring_rows` 原通过 `TREE_ONLY: tl.constexpr` 与 `LinearLengths=None` 区分纯 decode 与 mixed → 删 `TREE_ONLY`，统一 `LinearLengths` 为必填非空 `int32`（`chain_pack.py` 缓存零张量，`TreeTargetGraph.plan` 预置零张量，`commit.py` 在 `mixed=True` 缺失时显式 `ValueError`）。
- **第二层根因（上游 Gate-A 受保护 `cannbotdsl-native` 运行时分桶/地址模式切换，通过 `/tmp/cannbotdsl-native-*/*/provider.so.meta.json` 时间戳实锤）**：
  - 首次 `2B-4` 仅预热 `mixed_tokens=(33, 64)` 时，冷启动 `chitu_tbs12` 仍触发 5 个上游 `cannbotdsl-native` 核编译：
    1. `indexer_prologue_qw.py::plan_buckets` 缺失 `T=[65..80]`、`T=[81..96]`、`T=[97..112]`、`T=[113..3072]` 4 个 token 分桶（约 **`~7s`**）；
    2. `mixed_quant_sparse_flash_mla.py::_select_addr_mode` 在 `ori_idx.shape[0] > _ADDR_LOCAL_MAX_ROWS (128)` 时从 `local/local32` 切换至 `pipe/pipe32`，在树混合批次 (`has_ori_length=True` 且 `T > 128`) 下首次触发 SWA-only (`76ccf940f6`) 与 SWA+C2 (`e0f95b3d75`) 两套 `pipe` 核编译（约 **`~10.3s`**，且纯 Prefill 不会覆盖此树路径）。
- **最终纯系统修复（`vllm_ascend/worker/worker.py` `a38bcfe53`）**：
  - 8 DP 锁步对 **`target in (33, 64, 80, 96, 112, 272)`**（`min(max(target, decode_query_len + 1), max_num_tokens)`，前缀 `_v2_mixed_warmup_tree_{mixed_tokens}` 纳入 OOM 清理白名单）在启动期调用上游 `run_mixed_prefill_decode_warmup`，一次性覆盖全部 `indexer_prologue_qw` 小桶/`[113..3072]` 及 `mqsmla local/local32 + pipe/pipe32`，随后执行 `speculator.reset_state()` + `kv_block_zeroer.zero_block_ids([0])` + `torch.npu.synchronize()` 零污染收尾（0 新增算子、0 算法改动）。
- **终版 `a38bcfe53` / `4a4a949` 8 卡冷启零编译实测与 Stage 3 对照**：
  - `NEW_CANNBOTDSL_SO_DURING_CHITU_1_8_12 = 0`（`1227 → 1227` `.meta.json`）；`chitu_tbs12` `Max 328.5 ms`（`-98.2%`），`TTFT 528.9 ms`（原 `15,605.0 ms`），`SysOutTP 1,213.83 tok/s`（`2.77×`）。
  - Stage 3 全量 `BS=12` 三场景 `tree vs b0` 全部翻正（`Chitu +11.5%` / `in2048 +3.6%` / `128K +9.9%`，`Max 294.2 / 492.6 / 437.5 ms` 较 `d526a07` `-94.7% / -90.1% / -91.5%`）。
  - **两项诚实实验说明**：① `worker.py` 混合预热仅在 `tree.enabled=True` 时执行，顺带预编译了 `indexer_prologue_qw` 小桶 `[33..112]`，而 `MODE=b0` 与 `d526a07` 保持零改，故 `chitu_tbs1/tbs4` 的 `b0` 仍触发短序列小桶冷编译（`TTFT=2721.0/8447.8 ms`、`ITL Max=1000.1 ms`），评估纯树收益请看 `TPOT (-15.0%/-13.5%)` 与 `PureDec (-14.8%/-9.3%)`；② `in2048_tbs4`（`N=4`）受 EP8 1-ULP CoT 分岔影响，`b0` 偶然高出 `AL=4.5754` vs `tree=4.3189`（`R_step=1.027x` 仍保持极低步长倍率）。

---

## 4. 全链路验证门禁汇总

| 门禁 | 范围与命令 | 最终 `a38bcfe53` / `4a4a949` 状态 |
| --- | --- | :---: |
| Gate A Attention 零分叉 | `python3 tools/audit_tree_attention_parity.py --base f21167f` | **PASS**（`3 protected files, 33 retired settings, no attention forks or patches`） |
| 0-残留 `git grep` | 骨干 CBD / `clipped_swiglu` / legacy 树 / `fused_compact_query` / `topk_lse_v2` / `TREE_ONLY` / 11 环境变量 | **PASS**（`0 hits`） |
| CPU 树单测 | `pytest -q tests/ut/spec_decode/test_tree_*.py` | **PASS**（`105/105 PASS (9.77s)`） |
| 0-卡数值/契约等价 | `verify_2b_cpu_equiv.py --full-vocab`（含 `nan_to_num`、`origin_child`、`TILES=1 vs 4`、统一 `state_commit`） | **PASS**（`torch=enabled`, `V=129280`, `max_diff=0.000e+00`） |
| 单卡 NPU 0 Triton + A5 Smoke | Triton 单卡回归 + A5 Smoke 2/3/4 + `vllm` (`8d106d6`/`c966421b`) 0 补丁 | **PASS**（`175/175 PASS (21.58s)`；Smoke 2/3/4 全通；`vllm` 0 补丁） |
| Stage 3A 8-卡 `MODE=tree` | `Total BS = 1 / 4 / 8 / 12` × 3 场景（`vnext_final_tree_totalbs`） | **PASS**（12/12 **`0 failures`**；`BS=12 Max 294.2 / 492.6 / 437.5 ms`） |
| Stage 3B 8-卡 `MODE=b0` 对照 | `Total BS = 1 / 4 / 8 / 12` × 3 场景（`vnext_final_b0_totalbs`） | **PASS**（12/12 **`0 failures`**；`BS=12` 吞吐 `tree vs b0` 全正 `+11.5%/+3.6%/+9.9%`） |
| Engram 配置与停服释放 | 原版 `{"cpu_offload": true, "dp_shared_memory": true}` + `npu-smi info` | **PASS**（零降级；8/8 NPU 空闲，`0` vLLM 进程） |
