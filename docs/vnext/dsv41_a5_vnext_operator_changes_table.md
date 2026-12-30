# DeepSeek-V4.1 Ascend A5 MegaTree vNext 算子改动与瘦身对照表

> **状态**：正式交付版（2026-12-30）。全部静态 LOC 统计取自 `compute_loc_table.py d526a0788 a38bcfe53`；全部 8 卡实测数据取自最终锁定版本 `a38bcfe53`（远端镜像 `4a4a949`）的 Phase 2A / 2B-1..2B-4 终版冷启零编译验证、Stage 3A `MODE=tree` 与 Stage 3B `MODE=b0` 全量 12 档评测（8/8 NPU 已优雅停服释放空闲）。

- **版本范围**：基线 `d526a0788f9a611708c89ca9d6e5848fdba08744`（`d526a0788`，原 27 项总表 HEAD）→ Phase 2A `2608302ec` → 最终栈顶 **`a38bcfe53`**（`a38bcfe537f8bff220719cbdb5f8a5b15101eb08`，远端镜像 SHA `4a4a949` 逐字节一致；`2B-1` `dc3adccf3` / `2B-2` `c038481be` / `2B-3 Fixed4` `aea9504fb` / `2B-4` `a38bcfe53`；`vllm@c966421b` 0 补丁）
- **全仓 Diffstat (`d526a0788..a38bcfe53`)**：`75 files changed, 682 insertions(+), 6678 deletions(-)`（净 **`-5,996`** 行）
- **0-卡 & 单卡门禁（最终 `a38bcfe53` / `4a4a949` 全通）**：Gate A `PASS: 3 protected files, 33 retired settings, no attention forks or patches`、`git grep` 0 残留、CPU 树单测 `105/105 PASS (9.77s)`、全词表 CPU 数值等价 (`V=129280`) `max_diff=0.000e+00`、单卡 NPU 0 Triton 回归 `175/175 PASS (21.58s)`、单卡 A5 Smoke 2/3/4 全通。
- **核心瘦身达成**：`vllm_ascend/ops/triton/spec_decode/tree/` 由 **15 文件 / 2,872 raw (2,540 SLOC)** 瘦身至 **8 文件 / 970 raw (857 SLOC)**（**`-1,902 raw` / `-66.2%`，严格 `< 1,000`**）；`vllm_ascend/worker/v2/spec_decode/tree/` 由 **21 文件 / 2,271 raw (1,871 SLOC)** 收拢至 **14 文件 / 1,952 raw (1,595 SLOC)**（**`-319 raw`**）；骨干自定义融合（`cannbot_dsl/` 8 文件 + `clipped_swiglu.py` 1 文件）**`9 → 0` 文件（raw `1,177 → 0` / SLOC `937 → 0`，`-100%`）**；合并自定义算子 **`24 → 8` 文件，raw `4,049 → 970`（`-3,079`, `-76.0%`），SLOC `3,477 → 857`（`-2,620`, `-75.4%`）**。
- **最终停服状态**：Stage 3B 验收结束后 8/8 `Ascend950PR` 已优雅停服释放空闲；Engram 保持原版 `{"cpu_offload": true, "dp_shared_memory": true}` 零降级。

## 总览统计（`d526a0788` → `a38bcfe53`）

| 代码域 | 文件数（Base → vNext） | Base Raw → vNext Raw (Δ) | Base SLOC → vNext SLOC (Δ) | 8 卡实测影响 |
| --- | :---: | :---: | :---: | :---: |
| Backbone Fusion（含 `cannbot_dsl/`、`clipped_swiglu.py` 及 11 伴随文件） | 20 → 11（删 9，改 11） | 14,224 → 12,863 (**-1,361**) | 11,933 → 10,831 (**-1,102**) | 骨干去融合纯代价（`b0` `vNext` vs `d526a07`）：`BS=1 ITL p50` `23.9~24.1 → 24.7~24.8 ms`（`+0.7~+0.8 ms`，与 `d526a07` 骨干收益 `-0.8~-0.9 ms` 精确吻合）；2A `Chitu BS=1`: `23.3 → 24.1 ms` avg（`AL 4.9951` 精确一致） |
| Tree Triton Ops（`vllm_ascend/ops/triton/spec_decode/tree/`） | 15 → 8（删 7，改 5，留 3） | 2,872 → 970 (**-1,902**) | 2,540 → 857 (**-1,683**) | `2B-4` 冷启直跑 `BS=1/8/12`: **0 新增编译** (`Max 328.5 ms`)；Stage 3A `BS=12`: `Max 294.2 / 492.6 / 437.5 ms` |
| Worker Tree Runtime（`vllm_ascend/worker/v2/spec_decode/tree/`） | 21 → 14（删/并 7，留/改 14） | 2,271 → 1,952 (**-319**) | 1,871 → 1,595 (**-276**) | Stage 3A (`tree`) 与 Stage 3B (`b0`) 全量 12 档均 **`0 failures`**；全场景 `Total BS=12` 同代码 `tree vs b0` 全部翻正 |
| **合计（上述 3 域）** | **56 → 33** | **19,367 → 15,785 (-3,582)** | **16,344 → 13,283 (-3,061)** | 同代码 `BS=1` TPOT `-15.0% / -11.1% / -19.1%`；`BS=12` SysOutTP `+11.5% / +3.6% / +9.9%`（旧 `d526a07` 为 `-26.6% / -24.6% / -23.7%`） |

### 关键同代码「树 vs 链」实测锚点（`a38bcfe53` / `4a4a949`，`MAX_NUM_SEQS=2`, `dp_shared_memory=true`, `0 failures`）

| 场景与并发 | `MODE=b0`（链，`k=7, W=8`） | `MODE=tree`（树，`best-first B15/K8, W=16`） | 同代码净对比（树 vs 链） | 相对 `d526a07` 历史对照 |
| --- | --- | --- | --- | --- |
| `chitu_tbs1` | `AL=4.1614` (`985/3114`), `ITL=24.6/24.7/25.4/Max 28.3`, `TPOT=6.0/5.9/7.6`, `SysOutTP=116.08` | `AL=4.8823`, `ITL p50=24.7`, `TPOT=5.1`, `SysOutTP=185.27`（冷启无 Step 0 树 `vnext_2b4_cold_verified`: `AL=4.9951` `822/3284`, `ITL p50=24.7`, `TPOT=5.0`） | `AL +17.32%`, `R_step=1.000x`, `TPOT -15.0%`（冷启无 Step 0 `-16.7%`）, `SysOutTP +59.6%`（含树启动预热消除 b0 小桶编译效应） | 链 `AL=4.1614` 4 位精确一致；冷启无 Step 0 树 `AL=4.9951` (`822/3284`) 精确一致 |
| `in2048_tbs1` | `AL=3.9614` (`1035/3065`), `ITL=24.6/24.8/25.3/Max 28.1`, `TPOT=6.3/6.4/7.5`, `SysOutTP=151.14` | `AL=4.4118` (`930/3173`), `ITL p50=24.5`, `TPOT=5.6`, `SysOutTP=168.97` | `AL +11.37%`, `R_step=0.988x`, `TPOT -11.1%`, `SysOutTP +11.8%` | 链 `1035/3065` 与树 `930/3173` 均精确一致 |
| `gsm8k_128k_tbs1` | `AL=3.6303` (`1128/2967`), `ITL=24.6/24.8/25.3/Max 27.6`, `TPOT=6.8/6.6/7.4`, `SysOutTP=132.53` | `AL=4.4657` (`919/3185`), `ITL p50=24.6`, `TPOT=5.5`, `SysOutTP=158.87` | `AL +23.01%`, `R_step=0.992x`, `TPOT -19.1%`, `SysOutTP +19.9%` | 链 `1128/2967` 精确一致 |
| `chitu_tbs12` | `ITL=34.0/34.6/Max 321.8`, `TPOT=8.1`, `SysOutTP=1082.00` | `ITL=39.0/40.5/Max 294.2`, `TPOT=7.8`, `SysOutTP=1206.76` | `TPOT -3.7%` (`p90 -8.7%`), `SysOutTP +11.5%` | 旧 `d526a07` 为 `-26.6%`（`Max 5564.3 → 294.2 ms`） |
| `in2048_tbs12` | `ITL=33.5/33.2/Max 446.4`, `TPOT=8.7`, `SysOutTP=1039.58` | `ITL=37.6/37.8/Max 492.6`, `TPOT=8.8`, `SysOutTP=1077.15` | `TPOT +1.1%` (`p50 0.0%`, `p90 -3.8%`), `SysOutTP +3.6%` | 旧 `d526a07` 为 `-24.6%`（`Max 4972.3 → 492.6 ms`） |
| `gsm8k_128k_tbs12` | `ITL=33.9/32.9/Max 386.0`, `TPOT=9.8`, `SysOutTP=934.30` | `ITL=38.9/37.9/Max 437.5`, `TPOT=9.0`, `SysOutTP=1027.09` | `TPOT -8.2%` (`p50 -5.1%`, `p90 -7.9%`), `SysOutTP +9.9%` | 旧 `d526a07` 为 `-23.7%`（`Max 5135.5 → 437.5 ms`） |

---

## 一、原 27 项算子对照表（4 列）

> **处置标签**：`删除 (Deleted)` / `退回原生 (Reverted to Native)` / `简化保留 (Simplified & Retained)` / `保留 (Retained)`。

| 编号与处置状态 | 算子类型 / 名称 | 文件路径与 LOC（`d526a07` → `vNext` Raw / SLOC） | 原功能 → vNext 改动与 8 卡实测结论 |
| :---: | :---: | --- | --- |
| #1 **`删除 (Deleted)`** | `cannbot-dsl` / `cbd.norm_input`（含 `_native_rmsnorm_mxquant`） | `vllm_ascend/ops/cannbot_dsl/__init__.py`（307→0 / 251→0） | 原：预编译 DSO 缺失时调用 `npu_rms_norm_dynamic_mx_quant` 共享输出；vNext：**整目录删除**，退回原生 `norm` + 消费侧量化；2A `Chitu BS=1`: avg `23.3→24.1 ms` (`AL 4.9951` 精确不变)，Stage 3B `b0` `BS=1 ITL p50` 较 `d526a07` 回归 `+0.7~+0.8 ms`（精确吻合原骨干收益） |
| #2 **`删除 (Deleted)`** | `cannbot-dsl` / `clipped_swiglu_bf16` & `clipped_swiglu_mxquant` | `vllm_ascend/ops/cannbot_dsl/clipped_swiglu_mxquant.py`（80→0 / 63→0） | 原：CBD 单核 UB 融合 Clipped SwiGLU；vNext：**删除**，退回 `A5DeviceAdaptor.clipped_swiglu` 原生 PyTorch 实现（随 2A 骨干清理合并实测：`b0` `BS=1 p50 +0.7~+0.8 ms`） |
| #3 **`删除 (Deleted)`** | `cannbot-dsl` / `rmsnorm_mxquant` & `kv_norm_partial_rope`（含 `loader`/`accuracy`/`simd`） | `vllm_ascend/ops/cannbot_dsl/{rmsnorm_mxquant,kv_norm_partial_rope,loader,accuracy,simd}.py`（62→0, 83→0, 166→0, 132→0, 113→0 / 50→0, 66→0, 126→0, 104→0, 87→0） | 原：CBD 预加载与 DSO 封装；vNext：**整目录删除**，KV Norm + Partial RoPE 退回原生 `kv_norm` + `_apply_rotary`（随 2A 骨干清理合并实测：0 精度漂移） |
| #4 **`删除 (Deleted)`** | `cannbot-dsl` / `hc_post_collapse_rmsnorm_mxquant` | `vllm_ascend/ops/cannbot_dsl/hc_post_collapse_rmsnorm_mxquant.py`（174→0 / 143→0） | 原：opt-in 关闭的层间 mHC post + RMSNorm + MXFP8 融合；vNext：**删除**（原默认 OFF，0 性能回归） |
| #5 **`保留 (Retained)`** | `tilelang` / `candidate_block_max` | `vllm_ascend/ops/tilelang/candidate_block_max.py`（0 diff） | 100% 复用原主线核，服务 DSV4.1 C1 稀疏索引候选块打分；Stage 3A/3B `128K` 全档 `0 failures` (`PC=99.02%→99.54%`) |
| #6 **`保留 (Retained)`** | `tilelang` / `candidate_compact_lengths` | `vllm_ascend/ops/tilelang/candidate_compact_lengths.py`（0 diff） | 100% 复用原主线核，统计被选 block 有效可见长度；Stage 3A/3B `128K` 全档 `0 failures` |
| #7 **`保留 (Retained)`** | `tilelang` / `restore_candidate_indices_` | `vllm_ascend/ops/tilelang/restore_candidate_indices.py`（0 diff） | 100% 复用原主线核，还原块内候选逻辑索引；Stage 3A/3B `128K` 全档 `0 failures` |
| #8 **`退回原生 (Reverted to Native)`** | `ascendC` / `npu_rms_norm_dynamic_mx_quant`（R3 共享接入） | 伴随：`vllm_ascend/attention/dsa_v41.py`（2352→2328 / 2058→2036）、`model.py`（3260→3196 / 2812→2752） | 原：R3 在 `cbd.norm_input` 中跨 `wq_a`/`wkv` 共享 `(q_fp8, scale_e8m0)`；vNext：随 `cbd` 删除退回各模块原生独立路径（`fused_index=True` 保留 `qr = projection.quantize(qr)`；随 2A 骨干清理合并实测 `b0` `BS=1 p50 +0.7~+0.8 ms`） |
| #9 **`保留 (Retained)`** | `ascendC` / SWA/CSA 稀疏注意力与压缩写回 | 受保护 3 文件（0 diff） | 100% 复用 `mixed_quant_sparse_flash_mla`、`kv_compress_epilog_v2`、`inplace_partial_rotary_mul`（Gate A PASS；Stage 3A/3B 全绿，`0 failures`） |
| #10 **`保留 (Retained)`** | `ascendC` / QLI / QSLI 量化稀疏索引器 | 主线内核（0 diff） | 100% 复用主线前缀 Top-512 候选检索（Stage 3A/3B 全绿，`0 failures`） |
| #11 **`保留 (Retained)`** | `ascendC` / C2 Compressor | 主线内核（0 diff） | 100% 复用 `c2_project` / `pool_projected` + `pool_tree()` 父链前驱索引（Smoke 3 PASS；Stage 3A/3B 全绿） |
| #12 **`保留 (Retained)`** | `ascendC` / 量化线性层、MoE EP 通信与 mHC | 主线内核（0 diff；`mega_mhc`/`mega_mhc_qkv` 保留） | 100% 复用主线 FP8/MXFP4 MatMul、EP8 MC2 与 mHC；仅剥离 `shared_mx` CBD 透传，保留 `prequantized_mx`（Stage 3A/3B 全绿） |
| #13 **`保留 (Retained)`** | `ascendC` / Engram Fetch | 主线内核（0 diff） | 100% 复用 `deep_ep::engram_fetch_impl`（原版 `dp_shared_memory=true` 零降级；Smoke 4 PASS） |
| #14 **`简化保留 (Simplified & Retained)`** | `triton` / `mega_tree.py`（含折入 `_stable_top`/`_write_links`/`_selected_layout`） | `vllm_ascend/ops/triton/spec_decode/tree/mega_tree.py`（232→311 / 202→273） | 原：依赖 `fused_layout.py` 导入 `_stable_top`；vNext：仅折入 `best-first` 必需辅助函数与 `finalize_selected_tree_layout_triton`（stride 参数加 `do_not_specialize`），删除其余 legacy 逻辑；Stage 3A `Chitu BS=1 AL 4.8823 / in2048 BS=1 AL 4.4118 / 128K BS=1 AL 4.4657` |
| #15 **`删除 (Deleted)`** | `triton` / `clipped_swiglu.py` | `vllm_ascend/ops/triton/activation/clipped_swiglu.py`（60→0 / 47→0） | 原：A5 Triton 单核 BF16 Clipped SwiGLU；vNext：**删除**，退回 `device_op.py` 原生 PyTorch 实现（随 2A 骨干清理合并实测：`b0` `BS=1 p50 +0.7~+0.8 ms`） |
| #16 **`删除 (Deleted)`** | `triton` / `fused_layout.py` | `vllm_ascend/ops/triton/spec_decode/tree/fused_layout.py`（288→0 / 267→0） | 原：包含 legacy `prune_and_finalize` / `expand_tree_level_fast` 及 best-first 链表写入；vNext：**文件删除**，仅 best-first 必要 4 函数折入 `mega_tree.py`（0 额外开销） |
| #17 **`保留 (Retained)`** | `triton` / `greedy_reject.py` | `vllm_ascend/ops/triton/spec_decode/tree/greedy_reject.py`（165→165 / 151→151） | 保留整树向量化并行贪心验证与 `parents` 直传（0 diff，已含 `do_not_specialize`；Stage 3A 12 档 `0 failures`） |
| #18 **`退回原生 (Reverted to Native)`** | `triton` / `topk_lse_v2.py` | `vllm_ascend/ops/triton/spec_decode/tree/topk_lse_v2.py`（453→0 / 396→0） | 原：自定义 split TopK+LSE+Markov add 融合核与 stream 级缓存；vNext（`2B-2` `c038481be`）：**文件删除**，退回 `scoring.py` 原生 Option A（`x = logits + bias` → 单遍 `torch.nan_to_num(..., -inf)` → `topk` → `logsumexp`）；删 `VLLM_ASCEND_TREE_FUSED_TOPK_LSE` 与 `dflash/aclgraph.py` 预留块；Chitu 实测（vs `2B-1`）：`BS=1` p50 `+0.4 ms` / `BS=8` p50 `-0.1 ms` / `BS=12` p50 `-0.2 ms`（AL `4.9529 / 4.9221 / 5.0476`） |
| #19 **`简化保留 (Simplified & Retained)`** | `triton` / `a5_joint_topk.py` | `vllm_ascend/ops/triton/spec_decode/tree/a5_joint_topk.py`（325→173 / 282→154） | 原：自适应 `TILES=4/2/1`、`FLAT_GRID`、`GROUPS`、`_PRIVATE_WORKSPACES`、`reserve_private_scores` 与 env 开关；vNext（`2B-3 Fixed4` `aea9504fb` **胜出**）：单一固定 **`TILES=4`** 路径，删全部启发式/env/持久 workspace，保留精确 `BH=4/2/1` FP32 归约与 `do_not_specialize=["K_PAGE","K_ROW","S_PAGE","S_ROW"]`；Chitu 实测胜过 `TILES=1`：`BS=1` avg `24.7 vs 24.9 ms` / Max `29.0 ms`、`BS=12` avg `38.6 vs 39.2 ms` / p50 `40.0 vs 40.6 ms` / SysOutTP `1215.28 vs 1211.67 tok/s` |
| #20 **`简化保留 (Simplified & Retained)`** | `triton` / `a5_packed_pages.py` | `vllm_ascend/ops/triton/spec_decode/tree/a5_packed_pages.py`（231→128 / 210→112） | vNext（`2B-4`）：两核新增 **`do_not_specialize=["N"]`**，纯 Python 迁入 `kv_binding.py`；冷启 `chitu_tbs1/8/12` **0 Triton 新增编译**（`BS=12 Max=328.5 ms`） |
| #21 **`保留 (Retained)`** | `triton` / `node_commit.py` | `vllm_ascend/ops/triton/spec_decode/tree/node_commit.py`（82→82 / 72→72） | 保留接受路径 packed KV/Indexer 直接提交核（0 diff；Stage 3A 12 档 `0 failures`） |
| #22 **`简化保留 (Simplified & Retained)`** | `triton` / `state_commit.py` | `vllm_ascend/ops/triton/spec_decode/tree/state_commit.py`（53→35 / 48→30） | vNext（`2B-4`）：删 `TREE_ONLY: tl.constexpr`，`LinearLengths` 改必填非空张量；冷启 `chitu_tbs1/8/12` **0 Triton 新增编译**（`BS=12 Max=328.5 ms`） |
| #23 **`退回原生 (Reverted to Native)`** | `triton` / `fused_compact_query.py` | `vllm_ascend/ops/triton/spec_decode/tree/fused_compact_query.py`（301→0 / 266→0） | 原：3 个 Triton 核 + `CompactQueryWorkspace` 原地重排；vNext（`2B-1` `dc3adccf3`）：**文件删除**，退回 `transport.py` 13 行别名安全原生 `compact_tree_query_torch_`，`TreeQueryGraph` 保留 `self._rows`（并在捕获流初始化）；Chitu 实测（vs `2A`）：`BS=1` p50 `Δ+0.0 ms` (`24.4 ms`)、`BS=8` p50 `Δ+0.0 ms` (`35.5 ms`)、`BS=12` p50 `40.1 ms` / Max `284.5 ms` |
| #24 **`简化保留 (Simplified & Retained)`** | `triton` / `node_pool.py` | `vllm_ascend/ops/triton/spec_decode/tree/node_pool.py`（146→74 / 132→65） | 原：双核，`N: tl.constexpr`；vNext（Phase 2A）：统一 `_ancestor_rows_kernel`（`rows=8`）+ **`do_not_specialize=["N"]`** + `PWIDTH > 0` 保护；冷启 `chitu_tbs1/8/12` **0 Triton 新增编译** |
| #25 **`删除 (Deleted)`** | `triton` / `expand.py`、`prune_layout.py`、`finalize_layout.py`、`fused_tree_ops.py` | `vllm_ascend/ops/triton/spec_decode/tree/{expand,prune_layout,finalize_layout,fused_tree_ops}.py`（174→0, 160→0, 89→0, 171→0 / 144→0, 138→0, 79→0, 153→0） | 原：legacy 逐层 Beam 展开、裁剪、定型与小词表候选选择；vNext（Phase 2A）：**4 文件全部删除**，仅支持 `best-first`（CPU `105/105` + NPU 0 `175/175` 全通） |
| #26 **`保留 (Retained)`** | `triton` / `dspark_swa_indices.py` & `prepare_dflash_inputs.py` | 非 tree 目录主线文件（0 diff） | 100% 复用原核（Stage 3A/3B 全绿，`0 failures`） |
| #27 **`保留 (Retained)`** | `triton` / `engram_hash.py` & `engram_lookup.py` | 非 tree 目录主线文件（0 diff） | 100% 复用原核（原版 `dp_shared_memory=true`；Smoke 4 PASS） |

---

## 二、伴随文件清理与开关退场（4 列）

| 处置状态 | 模块 / 文件 | LOC（`d526a07` → `vNext` Raw / SLOC） | 改动说明 |
| :---: | --- | :---: | --- |
| **`退回原生 (Reverted to Native)`** | `vllm_ascend/device/device_op.py` | 2491→2470 / 2189→2170（-21） | 删除 `clipped_swiglu_bf16` 与 `clipped_swiglu_triton` 分派及无用 `envs` 导入，保留原生 PyTorch `clipped_swiglu` |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/attention/dsa_v41.py` | 2352→2328 / 2058→2036（-24） | 删除 `cbd`、`kv_norm_rope`、`can_share_mx`、`cbd.norm_input`；保留 `fused_index=True` 时 `qr = projection.quantize(qr)` 及全部树元数据路径 |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/models/deepseek_v41/model.py` | 3260→3196 / 2812→2752（-64） | 删除 `cbd`、`down_input`、`shared_mx` 及 CBD 分支；保留 `mega_mhc`/`mega_mhc_qkv`、`*, for_decode=False` 及 3 元组返回 |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/ops/fused_moe/{dataclass/shared_experts.py,fused_moe.py,shared_experts.py}` | 86→85, 1027→1014, 1644→1630（-28） | 删除 `shared_mx` 与 `cbd`/`down_input` 分支；保留 `prequantized_mx` |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/quantization/methods/{w4a8/w4a8_mxfp4.py,w8a8/w8a8_mxfp8.py}` | 642→637, 997→992（-10） | 删除 `accepts_cbd_mx` 属性 |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/worker/v2/aclgraph_utils.py` | 392→386 / 316→311（-6） | 删除 `preload_available_cbd_kernels` 与 `reserve_private_scores`；保留 `TreeFullGraphManager` |
| **`删除 (Deleted)`**（开关退场） | `vllm_ascend/envs.py` & `docs/source/user_guide/configuration/env_vars.md` | 120→106, 36→19（-31） | 移除 9 个骨干融合开关 + `VLLM_ASCEND_TREE_FUSED_TOPK_LSE` + `VLLM_ASCEND_TREE_HEAD_TILED_PRIVATE` 及 CBD 文档段 |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py` | `2B-2` 清理 | 删除 `_capture_stream` 自定义 `topk_lse_v2` workspace 预留覆写块 |
| **`简化保留 (Simplified & Retained)`** | `vllm_ascend/tree_config.py` | Phase 2A 收口 | 默认 `tree_builder_mode="best-first"`，拒绝 `"legacy"` / 非零 `depth_penalty` / `keep_origin_chain`；保留 DSpark/DFlash `validate_backend` 兼容 |
| **`保留 (Retained)`**（导入重指向） | `models/deepseek_v41/{cache_config,compressor,tree_metadata}.py` & `worker/v2/input_batch.py` | 仅 import 路径更新 | 指向收拢后的 `kv_binding`、`commit`、`rejection_sampler` |

---

## 三、`worker/v2/spec_decode/tree/` 瘦身收拢（21 → 14 文件，4 列）

| 处置状态 | 文件名 | LOC（`d526a07` → `vNext` Raw / SLOC） | 收拢去向与职责变化 |
| :---: | --- | :---: | --- |
| **`删除 (Deleted)`**（合并） | `acceptance.py` | 52→0 / 42→0 | 合并入 `rejection_sampler.py`（`TreeAcceptance`） |
| **`删除 (Deleted)`**（合并） | `node_pool.py`（worker） | 47→0 / 30→0 | 合并入 `chain_pack.py`（`allocate_layout`/`select_layout`/`reset_slot`/`publish`） |
| **`删除 (Deleted)`**（合并） | `state_rollback.py` | 12→0 / 6→0 | 合并入 `commit.py`（`predecessor_rows`） |
| **`删除 (Deleted)`**（合并） | `draft_tokens.py` | 48→0 / 34→0 | 合并入 `transport.py`（`TreeDraftTokensHandler`） |
| **`删除 (Deleted)`**（合并） | `kv_layout.py` + `shared_metadata.py` | 26→0, 12→0 / 16→0, 6→0 | 合并入 `kv_binding.py`（`LaneLayout`、`attach_tree_plan`） |
| **`删除 (Deleted)`**（合并） | `shape.py` | 37→0 / 26→0 | 合并入 `mixed_batch.py`（`TreeShape`） |
| **`简化保留 (Simplified & Retained)`** | `builder.py` | 388→179 / 352→158（-209） | 删全部 `legacy` 分支（`TreeBuildState`/`_expand_layer`/`_pool_capacity`），仅留 `best-first` |
| **`简化保留 (Simplified & Retained)`** | `layout.py` | 255→114 / 217→93（-141） | 删全部 legacy Triton定型/剪枝包装，仅留 `TreeLayout` + `finalize_tree_layout_torch` |
| **`简化保留 (Simplified & Retained)`** | `scoring.py` | 215→201 / 169→157（-14） | `2B-2`：删 `fused_tree_ops`/`topk_lse_v2`，统一原生 Option A + `torch.nan_to_num` + `origin_child` 空行掩码 |
| **`简化保留 (Simplified & Retained)`** | `speculator.py` | 183→180 / 159→156（-3） | 仅留 `best-first`（保留 `self._best_first = True`）；重指向内部导入 |
| **`简化保留 (Simplified & Retained)`** | `transport.py` | 60→109 / 50→87（+49） | 合并 `TreeDraftTokensHandler`；`2B-1` 用原生 `compact_tree_query_torch_` 替代 `fused_compact_query` |
| **`简化保留 (Simplified & Retained)`** | `kv_binding.py` | 44→136 / 36→108（+92） | 合并 `LaneLayout`、`attach_tree_plan` 及 `2B-4` 迁入的 `A5PlaneScratch`/`allocate_a5_scratch_plane`/`build_a5_verify_block_table`（函数内延迟 `import torch` 保持宿主零依赖） |
| **`简化保留 (Simplified & Retained)`** | `chain_pack.py` | 91→138 / 75→109（+47） | 合并 worker `node_pool` 函数；`2B-4` 始终写入非空 `int32` `plan["linear_lengths"]`（纯 decode 复用零张量缓存） |
| **`简化保留 (Simplified & Retained)`** | `commit.py` | 86→101 / 71→82（+15） | 合并 `predecessor_rows`；`2B-4` 去掉 `TREE_ONLY`，必填 `LinearLengths`（`mixed=True` 缺失直接 `ValueError`） |
| **`简化保留 (Simplified & Retained)`** | `full_graph.py` | 284→288 / 233→236（+4） | `2B-1` `TreeQueryGraph` 改为捕获 `compact_tree_query_torch_` 并在捕获流保留 `self._rows`；`2B-4` `TreeTargetGraph.plan` 预置零 `linear_lengths` |
| **`简化保留 (Simplified & Retained)`** | `mixed_batch.py` / `rejection_sampler.py` / `verify_state.py` | 43→75, 219→267, 91→86（+32, +48, -5） | 分别承接 `TreeShape`、`TreeAcceptance`、`prepare_workspace()` no-op 及内部导入收口 |
| **`保留 (Retained)`** | `__init__.py` / `metrics.py` | 3→3, 75→75（0 diff） | 保持 RedRSI 热更接口与宿主图计数不变 |

---

## 四、`BS=12` 混合批次纯系统尖峰修复（4 列）

| 处置状态 | 机制 / 文件 | 根因定位 | 纯系统修复方案与 8 卡实测结果 |
| :---: | --- | --- | --- |
| **`简化保留 (Simplified & Retained)`** | `ops/triton/spec_decode/tree/node_pool.py`（`_ancestor_rows_kernel`） | 原 `N: tl.constexpr` 在 mixed prefill+decode 下随批次总 token 数变化触发重复 Triton JIT 编译 | 改为运行时 `N` + `@triton.jit(do_not_specialize=["N"])`；冷启直跑 `BS=1/8/12`：**0 Triton 编译** |
| **`简化保留 (Simplified & Retained)`** | `ops/triton/spec_decode/tree/a5_packed_pages.py`（`_build_a5_scratch_slots_kernel`、`_fixed_tail_rows_kernel`） | 原 `N` 默认被 Triton 16/divisibility 特化，mixed 批次不同 `N` 触发重编译 | 两核均加 `@triton.jit(do_not_specialize=["N"])`；冷启直跑 `BS=1/8/12`：**0 Triton 编译** |
| **`简化保留 (Simplified & Retained)`** | `ops/triton/spec_decode/tree/state_commit.py` + `chain_pack.py` + `commit.py` + `full_graph.py` | 原 `TREE_ONLY: tl.constexpr` 与 `LinearLengths=None` 导致纯 decode 与 mixed 走两套编译特化 | 统一单核签名（去 `TREE_ONLY`，`LinearLengths` 恒为非空 `int32`）；冷启直跑 `BS=1/8/12`：**0 Triton 编译** |
| **`新增`（系统启动预热）** | `vllm_ascend/worker/worker.py`（`compile_or_warm_up_model`，终版 `a38bcfe53`） | 双层根因：第一层树侧 Triton 经上方 3 项修复已 **0 运行时编译**；第二层经 `/tmp/cannbotdsl-native-*/*/provider.so.meta.json` 实锤为上游 Gate-A 受保护 `cannbotdsl-native` 未预热分桶——首次仅预热 `(33, 64)` 时 `chitu_tbs12` 仍编译 5 个核（`ITL Max=17,285.8 ms`, `SysOutTP=453.24 tok/s`）：① `indexer_prologue_qw.py::plan_buckets` 缺失 `T=[65..80]`、`[81..96]`、`[97..112]`、`[113..3072]` 4 桶（`~7s`）；② `mixed_quant_sparse_flash_mla.py::_select_addr_mode` 在树混合 `has_ori_length=True` 且 `T > 128` 时从 `local/local32` 切到 `pipe/pipe32` 首次编译 SWA-only (`76ccf940f6`) 与 SWA+C2 (`e0f95b3d75`)（`~10.3s`） | 8 DP 锁步对 `target in (33, 64, 80, 96, 112, 272)` 调用上游 `run_mixed_prefill_decode_warmup`；**终版冷启零编译实测（`vnext_2b4_cold_verified`）**：`NEW_CANNBOTDSL_SO_DURING_CHITU_1_8_12 = 0`（`1227 → 1227` `.meta.json`），`BS=12 ITL Max = 328.5 ms`（**-98.2%** vs `18,429.5 ms`），`TTFT = 528.9 ms`（原 `15,605.0 ms`），`SysOutTP = 1,213.83 tok/s`（**2.77×**）；Stage 3A 全场景 `BS=12 Max` 压至 `294.2 / 492.6 / 437.5 ms`（`SysOutTP +11.5% / +3.6% / +9.9%` vs 同代码 `b0`） |
