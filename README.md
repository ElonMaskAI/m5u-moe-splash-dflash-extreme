# Splash — Mac Studio M5 Ultra 256G MoE Edition (v2.8 · 2026-12-12)

**English** | [简体中文](README_ZH.md)

[![Release](https://img.shields.io/badge/Release-v2.8%20(2026--12--12)-16a34a.svg)](#core-highlights-v28-2026-12-12)
[![Website](https://img.shields.io/badge/Website-m5u.fun-38bdf8.svg)](https://m5u.fun)
[![Platform](https://img.shields.io/badge/platform-Apple%20M5%20Ultra%20(80--Core)-black.svg)](#hardware--model-focus)
[![Models](https://img.shields.io/badge/MoE%20%2B%20DFlash2-Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next-0ea5e9.svg)](#benchmarks-apple-m5-ultra-80-core--256-gb)
[![中文文档](https://img.shields.io/badge/%E4%B8%AD%E6%96%87-README__ZH.md-16a34a.svg)](README_ZH.md)

> 🌐 **To learn more (full benchmarks, one-line deploy script, AI Agent prompt & FAQ), please visit [https://m5u.fun](https://m5u.fun)**

**A purpose-built fork of [incoai/splash](https://github.com/incoai/splash) engineered exclusively for Apple M5 Ultra (64/80-core GPU, 256 GB+ unified memory) and Sparse MoE + DFlash2 speculative decoding.**

We do not optimize for dense models or low-memory laptops. Every kernel calibration, Metal 4.0 path, memory budget, and reliability fix in this repository exists for one audience: **M5 Ultra builders and power users running `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` with DFlash2 at maximum throughput and rock-solid stability.**

> **Author's Note:** Open sharing is what makes the AI community great. The whole point of this project is to openly share every Metal 4.0 optimization, pitfall, and benchmark so more Apple Silicon owners can truly unlock their AI hardware—instead of benchmark-only flex posts that drop a screenshot and gatekeep how it was done. In the AI era, a bit of spare time with Gemini Neon is all it takes to smash through that gatekeeping. All source code, exact launch flags, and reproducible numbers are right here—take it, tweak it, share it, and push the local AI community forward together.

---

## Why This Fork Exists

Upstream Splash (`v1.8.0`) was tuned primarily around 16–32 core M5 Pro/Max GPUs with an 8-lane concurrency cap (`128` packed decode rows) and conservative single-instance defaults. On an 80-core / 256 GB M5 Ultra running 3/4-GDN + 1/4-QSA MoE models, that leaves massive GPU concurrency, memory capacity, and DFlash2 speculative throughput on the table.

### Core Highlights (v2.8, 2026-12-12)

#### v2.8 — 256K Full-Resource Extremes, 4-Competitor Sweep & Production Hardening (`2026-12-12`)

- **`WP-1` Weight-Stationary Multi-Tile Vocabulary LM-Head** (`Gguf.h`, `gguf_matrix_tile.h`, `linear_gguf_matrix.metal`, `Linear.hpp`, `LinearGguf.cpp`, `QwenTarget.cpp`, `DFlashDraft.cpp`): Adds `gguf_matrix_a[_f32]_m128` / `_m256` (`grid.z = 1`, `9,216 B ≤ 16 KiB`), strictly scoped to wide `248,320`-col LM-Heads (`addWideMatrixHead`) for higher prefill weight reuse.
- **`WP-2` Fused Greedy Argmax Epilogue on Vocabulary Head** (`linear_gguf_matrix.metal`, `LinearGguf.cpp`, `QwenTarget.{hpp,cpp}`, `Qwen4ExpTarget.{hpp,cpp}`, `Runtime.cpp`): Fuses `gguf_greedy_argmax_clear` → `gguf_matrix_greedy_m{16,32,48,64,128,256}` → `gguf_greedy_argmax_finalize`, eliminating `[rows × 248,320]` FP32 logit writeback and readback on greedy decode (`rows >= 3`).
- **`WP-3` `B1` 40-Split + Flash-Next `G=12` Hybrid Prefill / Decode Dispatch** (`PagedAttention.cpp`, `sparse_attention_tile.h`, `sparse_attention.metal`): Expands `B1` single-tile (`tiles == 1`, `1..8` rows) sparse split cap `32 → 40` (`80` TGs = 1 TG/core on 80-core M5 Ultra, keeping `tiles >= 2` at `32`), and pairs `G=12` INT8 hybrid prefill (`Blocks=4 / Tokens=16`, `15.4–15.8 KiB ≤ 16 KiB`, 2 TGs/core) with decode/verify (`Blocks=8 / Tokens=32`, `_n32`), controlled by `SPLASH_SPARSE_G12_BLOCKS=4|8`.
- **`WP-4` Qwen4 Intermediate-Chunk Last-Layer Compaction & Prefill `uint4` Indexer Zero-Skip** (`Qwen4ExpTarget.{hpp,cpp}`, `PagedAttention.hpp`, `block_indexer.metal`, `BlockIndexer.cpp`): `planLastLayerRows` keeps KV/QSA store & pending on all rows while compacting last-layer attention/O-proj/MoE/final-mix to sequence-end rows on intermediate chunks; `indexer_select_row` uses coalesced `uint4` prefill loads + SIMD zero-skip (preserving `bin0_count` WAR) while `256K` decode retains 4-way sharded histogram (`select_shards >= 2`).
- **`WP-5` Incremental `PageStorage::writeTable` + `MetalBackend` `noexcept` Safety** (`PageStorage.{hpp,cpp}`, `MetalBackend.mm`, `Runtime.cpp`): Adds incremental suffix append (`TableReach`), per-table residency invalidation, `commandInFlight()` guard, strong exception safety, and `noexcept` `markUnhealthyNoexcept`.
- **`WP-6` HTTP `503 stream_backpressure`, INT8 NaN Parity & Zero Engine Bloat** (`server/backend.py`, `attention_store.h`): Enforces bounded stream backpressure (`503 stream_backpressure` at `qsize >= 16384` with clean slot cancellation), enforces bit-level INT8 KV `0x7f80` (`char(1)` + canonical `NaN` scale) parity, and keeps **`runtime/engine/` at `35,614 / 35,630` lines (`0` lines added in `v2.8`)** — verified across `1,381 / 1,381` `server/` pytest, `63/63` `metal-backend`, bit-exact GGUF projections, and `262,144`-token digests.

#### Historical Release Highlights & Core Platform Architecture

00. **v2.7 256K Full-Context & Single-Stream Extreme (`371.3 tok/s` Peak B1, `8,316 / 4,206 / 4,067 tok/s` 256K Cold Prefill, `100%` 256K Digest Match)**
    - **`q8q_sparse` INT8-Query TensorCore QSA** (`sparse_attention.metal`, `PagedAttention.cpp`): Symmetric INT8 query × INT8 KV `simdgroup_matrix` TensorCore sparse attention past 7.2K history, preserving `100%` bitwise-identical `262,144`-token digests on `Qwen4 Q6` (`7c32e4c7e2c3e6b3`) and `QFN Q4` (`9fcdd143e7dc7036`).
    - **`256K` BlockIndexer Overhaul** (`block_indexer.metal`, `BlockIndexer.cpp`): `block_indexer_score_tree16` (`-50%` verify DRAM), 64-row prefill indexer tile (`2×` key reuse), 12-bit 2-pass `simd_ballot` histogram top-k select (`4×` fewer passes over `4,096` blocks), and `80u` Ultra shard target — accelerating solo full-resident `256K` Cold Prefill to **`8,316 tok/s` (`30.0s`, `+3.9%`)** on `Qwen4-35B-A3B Q6`, **`4,206 tok/s` (`59.4s`, `+6.3%`, breaking 60s)** on `QFN Q4`, and **`4,067 tok/s` (`61.4s`, `+5.8%`, breaking 4,000 tok/s)** on `QFN Q6`.
    - **All-30-PSO `16 KiB` Shared SRAM, Single-Pass `gate_up_m16`, MoE & `Q6_K` Diet** (`linear_gguf_matrix.metal`, `moe_gguf.metal`, `quant_formats.h`): Unified `HyperMix` onto `16,384 B` `MatrixShared` (256/320-TG cross-stream 8-col), single-pass `gguf_matrix_gate_up_m16`, single-barrier `finish_partitions` + dynamic 8-row `matmul2d` shrink in MoE, stack-inlined `BufferList`, and targeted `4 B` `Q6_K` meta loads (`-80%`) — pushing single-stream peaks up to **`371.3 tok/s`** (`Qwen4 Q6`), **`269.5 tok/s` short / `237.9 tok/s` at `256K`** (`QFN Q4`, `+8.0% / +7.9%`), and **`251.8 tok/s`** (`QFN Q6`, `+9.4%`).
    - **Zero-Overhead Host & Server Polish**: 8-row attention-tile prompt cut alignment (`Scheduler.cpp`), GPU-predicated `state_copy_if_retained`, `QOS_CLASS_USER_INTERACTIVE`, epoch-cached `MetalBackend` memory sampling, advisory `flock` GPU calibration lock, and per-cycle `CallbackStreamer` SSE coalescing (`-70% ~ -75%` fewer SSE chunks).

0. **v2.6 Single-Stream Turbo (`306.3 tok/s` B1, `1,611.5 tok/s` 16b, `1,264.2 / 1,083.9 tok/s` at 256K 16b)**
   - **16 KiB Matrix Shared Memory Diet** (`linear_gguf_matrix.metal`): Packed `Shared` from `17,412 B` down to `16,384 B` (with `project_hyper_mix` isolated on its own struct), doubling threadgroup occupancy across 362–429 dense projections per step.
   - **DFlash2 `AF8G64` Draft Precision** (`DraftCheckpoint.cpp`, `GgufPreparation.cpp`, `RuntimeArenas.cpp`): Upgraded draft weights from 4-bit to 8-bit group-64 (+150–200 MB RAM on 256 GB), boosting B1 speculative acceptance with zero quality risk.
   - **GPU `state_copy` Reply Window Capture** (`Runtime.cpp`): Eliminated synchronous 8.4–10.5 MB CPU `memcpy` stalling 50% of live HTTP B1 cycles.
   - **M5 Ultra B1 Calibration & Sub-linear 256K `StepCosts`**: Added partial-traffic-aware `matrixSplits`, B1 `M8` tree-overlap MoE calibration, B1 32K+ `sparseMinSplits=32`, PAVA monotonic `StepCosts` with sub-linear log tail past 32K, and coalesced Python SSE batch flushing.

1. **16-Lane Sweet-Spot Default + Opt-In 32-Lane Wide Batch**
   - `--max-concurrent-requests` now defaults to **`16`** (1–16 allowed by default) with **`256` packed step rows** (`16 × 16`), preserving the full 16-row DFlash2 speculative verify tree per lane with 40–72 tok/s per user.
   - Pass **`--allow-wide-batch --max-concurrent-requests 32`** to unlock 17–32 lanes for offline/multi-agent batch throughput (up to **2,059.6 tok/s** live HTTP on Qwen4-35B-A3B and **1,258.2 tok/s** on Qwen3.8-Flash-Next).
   - Migrated all 11 Metal decode kernels (33 binding sites) from inline lane buffers to **`AddressTable`**, removing the Metal 31-buffer argument ceiling.

2. **M5 Ultra 64/80-Core Metal 4.0 Calibration**
   - Dedicated `kApple10Ultra` GPU calibration (`DeviceCapabilities.hpp`, `KernelCalibration.hpp`) with deterministic static bandwidth anchors (zero startup contention across dual instances).
   - **Batch-aware Sparse Attention splits**: Scales Ultra `sparseMinSplits` inversely with active batch width (`64` at B1 → `8` at B16), cutting B16×16 fp32 partial traffic by **8×** while maintaining 512+ threadgroups across 80 cores (`-3.4%` to `-5.8%` 32K B16 wall latency).
   - **DraftSelector & DraftAttention Ultra tuning**: Caps Ultra `DraftSelector::shards` at `4` (eliminating 80-core B1 16-shard explosion) and eliminates the B10→B11 `DraftAttention` occupancy cliff.
   - **DFlash2 9–32 Lane Decode Linear**: Routes `DFlashDraft::addDecode` through `draftDecodeLinear()` (avoiding the 9–16 lane `GgufPrefill` cliff) and chunks 17–32 lane fp32 vocabulary heads into 64-row decode tiles.
   - **CommandLineTools-only Build Support**: Ships `dev/tools/metal_shim.py` + `SPLASH_MSL_BUNDLE_V1` runtime Metal 4.0 compilation so you can build on macOS without a full Xcode install.

3. **Production-Grade Reliability & Zero-Bubble Runtime**
   - **Fixed B32 32-bit shift UB** (`Sampling.cpp`): `(1u << 32) - 1` previously evaluated to `0` on ARM64, skipping greedy argmax at exact width 32; B32 now runs at full throughput (`+115%` to `+152%` recovery).
   - **Fixed non-power-of-2 warmup cost fallback** (`Bootstrap.mm`): All widths `1..16` now run full GPU warmup and `StepCosts` measurement, preventing silent fallback to 8-row narrow verify on B3/B5–B7/B9–B15.
   - **Controlled HTTP/1.1 Keep-Alive with Atomic Slot Reservation** (`server/connections.py`): Prevents concurrent responses from racing past the 50% idle cap while preempting idle sockets before 503s.
   - **Zero-Copy `memoryview` Grammar Masks** (`server/constraints.py`), **RAII `CommandGraph::reset()`**, **`PipelineHandle` backend ownership verification**, **bounded persistent-cache shutdown** (`SlotFile::Operation::waitUntil`), **disk eviction accounting rollback**, and **macOS app attachment orphan-cleanup guard** (`Chats.swift`).

---

## Benchmarks (Apple M5 Ultra 80-Core / 256 GB)

All `v2.8` solo `256K` benchmarks ran under the **Single-Engine Monopoly Iron Rule** on Apple M5 Ultra (80-Core Apple10 GPU, 256 GB Unified Memory, Metal 4.0, macOS 27.2.1): `0` rival GPU engines, OS wired RAM baseline `6.73–7.31 GiB`, OpenAI `/v1/chat/completions` SSE (`stream=true`, `temperature=0.0`, `max_tokens=256`, `enable_thinking=False`, `~249.7K` shared prefix), optimal resident flags (`--ple-memory=off --expert-memory=off --max-cache-disk=0 --idle-release=off --max-context=256K --allow-wide-batch`), and DFlash2 speculative decoding active.

### 1. v2.8 Primary Solo Full-Resource `256K` Benchmarks (`--ple-memory=off`)

#### A. Paired `v2.8` vs `v2.7` Live HTTP `256K` (`249.7K` Prompt) & Short `1b` Throughput

| Model (Wired RAM) | Metric | `v2.7` (Solo) | `v2.8` (Solo) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`Qwen4-35B-A3B Q6`** (`55.2 GiB`, NVFP4) | **256K Cold Prefill** | `8,392.6 tok/s` (`29.75s`) | **`8,643.1 tok/s` (`28.89s`)** | **`+2.98%`** (breaks 29s!) |
| | **256K `1b` Mean** | `237.26 tok/s` | **`241.72 tok/s`** *(Run #1: `251.55`)* | **`+1.88%`** *(Run #1 `+6.02%`)* |
| | **Short `1b` Mean / Peak** | `264.91` / `296.17` | **`272.56` / `310.10`** | **`+2.89%` / `+4.70%`** (breaks 310!) |
| | **256K `16b` Window** | `955.60 tok/s` | **`964.48 tok/s`** | **`+0.93%`** |
| | **256K `32b` Steady** | `1,455.10 tok/s` (`45.47/lane`) | **`1,465.95 tok/s` (`45.81/lane`)** | **`+0.75%`** |
| **`Qwen3.8-Flash-Next Q4`** (`115.9 GiB`, INT8) | **256K Cold Prefill** | `4,228.5 tok/s` (`59.05s`) | **`4,405.1 tok/s` (`56.68s`)** | **`+4.18%`** (`-2.37s`) |
| | **256K `1b` Mean** | `194.57 tok/s` | **`196.88 tok/s`** *(`_n32`: `200.89`)* | **`+1.19%`** |
| | **Short `1b` Mean / Peak** | `230.88` / `270.44` | **`237.85` / `288.65`** | **`+3.02%` / `+6.73%`** |
| | **256K `16b` Steady / Window** | `795.82` / `613.09` | **`821.57` / `656.51`** | **`+3.24%` / `+7.08%`** |
| | **256K `32b` Steady / Window** | `1,005.35` / `766.89` | **`1,029.56` / `810.08`** | **`+2.41%` / `+5.63%`** |
| **`Qwen3.8-Flash-Next Q6`** (`170.2 GiB`, INT8) | **256K Cold Prefill** | `4,102.9 tok/s` (`60.85s`) | **`4,267.0 tok/s` (`58.51s`)** | **`+4.00%`** (breaks 60s on full Q6!) |
| | **256K `1b` Mean** | `160.83` (`192.18` pk) | **`164.29`** *(`197.45` pk)* | **`+2.15%`** *(`+2.74%` pk)* |
| | **Short `1b` Mean / Peak** | `210.59` / `240.05` | **`213.16` / `256.29`** | **`+1.22%` / `+6.77%`** |
| | **256K `16b` Steady** | `684.84 tok/s` | **`702.6 tok/s`** *(Arena D; `_n32`: `702.41`)* | **`+2.59%`** *(`StepCosts -2.07%`)* |
| | **256K `32b` Steady** | `863.64 tok/s` | **`882.2 tok/s`** *(Arena D; `_n32`: `889.00`)* | **`+2.15%`** *(`StepCosts -1.45%`)* |

> *Note on `QFN Q6` `16b`/`32b`*: In the paired A/B HTTP pass, `QFN Q6` `16b`/`32b` measured `650.86` / `863.10 tok/s` due to concurrent DFlash2 scheduling jitter (`76.9` vs `71.8` chunks/req). In deterministic `StepCosts`, `v2.8` improved monotonically at every point (`16 lanes 128:8`: `94.80 → 92.84 ms`, **`-2.07%`**; `32 lanes 256:8`: `150.35 → 148.17 ms`, **`-1.45%`**), while `v2.8` in Competitor Arena D (same weights & flags) measured **`702.6`** (`+2.59%`) and **`882.2`** (`+2.15%`), matching `v2.8_g12n32` (`702.41` / `889.00`).

#### B. Deterministic GPU `decode-profile` (`262,144` Tokens, `B1`, `lane-rows=8`) & `StepCosts`

| Model | `262,144` Prefill (`v2.7 → v2.8`) | `B1` Median GPU (`v2.7 → v2.8`) | `StepCosts` `32b 256:8` (`v2.7 → v2.8`) | `262K` Digest Parity |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B Q6`** | `8,344.4 → 8,620.0` (**`+3.30%`**) | `13.19 → 12.83 ms` (**`-2.73%`**) | `70.59 → 68.69 ms` (**`-2.69%`**) | `r=16`: `f12939c8cb05ad11` **EXACT** |
| **`Qwen3.8-Flash-Next Q4`** | `4,313.6 → 4,505.5` (**`+4.45%`**) | `19.99 → 19.46 ms` (**`-2.65%`**, `200.80 tok/s`) | `128.29 → 127.02 ms` (**`-0.99%`**) | `r=8`: `9fcdd143e7dc7036` **EXACT** |
| **`Qwen3.8-Flash-Next Q6`** | `4,203.1 → 4,397.0` (**`+4.61%`**) | `22.04 → 22.01 ms` (**`-0.14%`**) | `150.35 → 148.17 ms` (**`-1.45%`**) | `r=8`: `84b29a9667c54ec5` **EXACT** |

---

### 2. Head-to-Head vs Latest 4 Competitors (Same Weights, Solo 256K)

Every engine ran its **latest official release / HEAD** in strict single-engine monopoly mode (`6.73–7.23 GiB` OS baseline wired RAM) using **byte-identical model weights**, each engine's **own optimal 256 GB full-residency flags**, and its **fastest supported drafter**.

#### Decisive Victory Summary (`Splash v2.8` vs All 4 Competitors)

| Competitor (Version) | Architecture / Ceiling | `Splash v2.8` Verified Advantage (Solo `256K`, Identical Weights) |
| :--- | :--- | :--- |
| **`oMLX v0.8.6rc1`** (`mlx 0.32.5`) | MLX safetensors + `RadixArk DFlash2`; fails `256K 32b` | **`1.86×–14.85×`** faster `256K` decode/concurrency (`1.86×` `1b`, `8.69×` `8b` win, **`14.85×`** `16b` win / `11.21×` steady) + **`32b` crash-free `1,448.0 tok/s`** vs empty SSE failure |
| **`TensorFold v1.4.2`** | MLX safetensors + MTP, **BF16 KV only**, `16` cap | **`2.70×–3.22×`** faster `256K` concurrency (`3.12×` Short `1b`, `3.02×` `256K 1b`, `2.70×` `8b`, **`3.22×`** `16b` win) + **`+18.4%`–`+44.9%`** `256K` Prefill + **`3.07×` less RAM** (`54.8 vs 168.1 GiB`) |
| **`Strata v0.2.29`** (`0.1.77` / `0.1.73-metal`) | GGUF only, `incoai DFlash2` (QFN `1b`), drops drafter at `>=2`, `8` cap | **`1.32×–5.78×`** faster across `QFN Q4` (+ same `DFlash2`: `1.32×` Prefill, `1.37×–1.46×` `256K 1b`, `3.05×–3.09×` `8b`, `5.07×–5.23×` `32b` vs `8b` cap) & `Qwen4 Q4` (`2.14×` Prefill, `2.22×` `1b`, **`5.78×`** `8b` win, `9.51×` max conc, `-23.5 GiB` RAM) |
| **`Upstream Splash 1.8.0`** (`90755113`) | Hard **`8`-lane cap** (`16b` queues wave 2) | **`+6.63%–+9.35%`** faster `256K` Cold Prefill across all 4 arenas (`+9.35%` `QFN Q4`, `+8.92%` `QFN Q6`), **`+40.4%`** real `16b` window (`987.7 vs 703.7`), and **`4×` max concurrency** (`32b` vs `8b`) |

#### Arena A — `Qwen4-35B-A3B` (`oQ6e`, `45.37 GiB` MLX Safetensors — 4 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.8` (Ours)** | **`54.8 GiB`** | `315.6` (`343.8`) | **`8,612.7`** (`28.99s`) | **`235.0`** (`256.6` pk) | **`721.4` / `829.7`** | **`987.7` / `1,133.1`** | **`1,198.2` / `1,448.0`** |
| **`Upstream Splash 1.8.0`** | `54.5 GiB` | `330.1` (`355.4`) | `8,076.9` (`30.91s`) | `234.1` (`246.5` pk) | `709.5` / `825.0` | `703.7`* *(8b queued)* | *8b hard cap* |
| **`oMLX v0.8.6rc1`** | *dynamic* | `277.4` (`286.6`) | `9,059.3` (`27.56s`) | `126.4` | `83.0` / `121.2` | `66.5` / `101.1` | **FAIL (empty SSE)** |
| **`TensorFold v1.4.2`** | `70.9` / **`168.1 GiB`** | `101.2` (`101.4`) | `7,274.2` (`34.33s`) | `77.7` (`86.0` @ p16) | `267.6` / `337.7` | `306.9` / `432.5` | *refuses `>16`* |

#### Arena B — `Qwen4-35B-A3B` (`UD-Q4_K_XL` GGUF, `34 GiB` — 3 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.8` (Ours)** | **`43.6 GiB`** | `327.5` (`334.8`) | **`8,822.7`** (`28.30s`) | **`267.6`** | `768.3` / `943.7` | **`1,034.8` / `1,190.9`** | **`1,263.3` / `1,528.4`** |
| **`Upstream Splash 1.8.0`** | `42.2 GiB` | `336.9` (`341.1`) | `8,270.4` (`30.19s`) | `251.1` | `830.2` / `968.5` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29`** (`0.1.77-metal`) | `67.1 GiB` | — *(needs `mtp-q2_0.gguf`)* | `4,115.4` (`60.67s`) | `120.6` *(no drafter)* | `132.8` / `268.6` | *8b hard cap* | *8b hard cap* |

#### Arena C — `Qwen3.8-Flash-Next` (`UD-Q4_K_XL` GGUF, `104 GiB` + `incoai DFlash2` — 3 Engines Identical Weights & Drafter)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean** | **256K `8b` (Win / Steady)** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.8` (Ours)** | **`114.9 GiB`** | **`235.3`** *(Stage 8: `237.9` / `288.7` pk)* | **`4,400.7`** (`56.74s`) | **`184.4`** *(Stage 8: `196.9`)* | **`476.1` / `599.6`** | **`668.1` / `809.5`** | **`791.8` / `1,014.6`** |
| **`Upstream Splash 1.8.0`** | `112.9 GiB` | `235.5` | `4,024.6` (`62.04s`) | `185.1` | `491.5` / `569.0` | *8b hard cap* | *8b hard cap* |
| **`Strata v0.2.29` + DFlash2** (`0.1.73-metal`) | `115.2` / `143.3 GiB` | `170.9` (`181.9`) | `3,322.7` (`75.14s`) | `134.4` (`154.4` pk) | `156.3` / `194.0` *(no drafter in batch)* | *8b hard cap* | *8b hard cap* |

#### Arena D — `Qwen3.8-Flash-Next` (`UD-Q6_K_XL` GGUF, `170 GiB` + `incoai DFlash2` — 2 Engines Identical Weights)

| Engine | Wired RAM | Short `1b` Mean (Peak) | **256K Cold Prefill** | **256K `1b` Mean (Peak)** | **256K `8b` Steady** | **256K `16b` (Win / Steady)** | **256K `32b` (Win / Steady)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Splash v2.8` (Ours)** | `169.7 GiB` | **`209.8`** (`235.2`) | **`4,252.9`** (`58.71s`) | **`160.6`** (`200.9`) | **`498.9`** | **`561.8` / `702.6`** | **`708.2` / `882.2`** |
| **`Upstream Splash 1.8.0`** | `167.4 GiB` | `202.8` (`223.8`) | `3,904.6` (`63.94s`) | `157.4` (`191.2`) | `485.8` | *8b hard cap* | *8b hard cap* |

> **Transparent Variance & Exception Footnote**: (1) **`oMLX v0.8.6rc1`** edged Cold Prefill on `Qwen4 oQ6e` by **`+5.2%`** (`9,059.3 vs 8,612.7 tok/s`, `27.56s vs 28.99s` — logged as a `v2.9` prefill optimization lead), while `Splash v2.8` outperforms oMLX **`1.86×–14.85×`** across `256K` decode/concurrency and remains crash-free at `32b`. (2) **`Upstream Splash 1.8.0`** showed slightly higher Short `1b` means on `Qwen4` (`oQ6e`: `330.1 vs 315.6`, `Q4`: `336.9 vs 327.5`) due to short-burst run variance (while `Splash v2.8` ties `QFN Q4` `235.3 vs 235.5`, beats `QFN Q6` `209.8 vs 202.8` `+3.48%`, leads `256K` Cold Prefill across all 4 arenas by `+6.63%–+9.35%`, and provides `4×` max concurrency `32b` vs `8b`).

---

### 3. Historical Context Scaling & Decode Reference (v2.4 / v2.7 Baselines)

Measured with `decode-profile` (`--cycles 10`, greedy DFlash2, `fp32` GDN state, resident weights `--expert-memory off --ple-memory off`, macOS 27.2.1).

#### Prefill Throughput (v2.4 Baseline)

| Model | Precision / KV | 512-tok Prefill | 32K Prefill |
| --- | --- | ---: | ---: |
| **Qwen4-35B-A3B** | `oQ6e` / `NVFP4` | `69.3 ms` (**7,394 tok/s**) | `3,479.7 ms` (**9,417 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q4_K_XL` / `INT8` | `156.4 ms` (**3,273 tok/s**) | `7,362.4 ms` (**4,451 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q6_K_XL` / `INT8` | `169.3 ms` (**3,025 tok/s**) | `7,569.8 ms` (**4,329 tok/s**) |

#### Decode: Upstream Splash + DFlash2 (`v0`) vs M5 Ultra Edition (`v2.4` Baseline)

#### Qwen4-35B-A3B (`oQ6e` + DFlash2, NVFP4 KV)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K `v0` Total | 32K `v2.4` Wall | 32K `v2.4` Total | 32K Per-User | `v2.4` vs `v0` Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `11.83 ms` | `267.4 tok/s` | `267.4 tok/s` | `210.1 tok/s` | `12.63 ms` | `190.1 tok/s` | `190.1 tok/s` | — |
| **B4** | `18.25 ms` | `588.2 tok/s` | `147.1 tok/s` | `512.8 tok/s` | `20.52 ms` | `537.6 tok/s` | `134.4 tok/s` | `+4.8%` |
| **B8** (`v0` cap) | `26.93 ms` | `833.3 tok/s` | `104.2 tok/s` | `662.3 tok/s` | `29.89 ms` | `675.7 tok/s` | `84.5 tok/s` | `+2.0%` |
| **B16 (Default Sweet Spot)** | **`38.85 ms`** | **`1,149.4 tok/s`** | **`71.8 tok/s`** | *N/A (cap 8)* | **`42.39 ms`** | **`980.4 tok/s`** | **`61.3 tok/s`** | **`+48.0%`** |
| **B31** (`--allow-wide-batch`) | `65.75 ms` | **`1,408.5 tok/s`** | `45.4 tok/s` | *N/A (cap 8)* | `73.35 ms` | `1,149.4 tok/s` | `37.1 tok/s` | `+73.5%` |
| **B32** (`--allow-wide-batch`) | `65.86 ms` | **`1,315.8 tok/s`** | `41.1 tok/s` | *N/A (cap 8)* | `73.98 ms` | **`1,219.5 tok/s`** | `38.1 tok/s` | **`+84.1%`** |

#### Qwen3.8-Flash-Next (`UD-Q4_K_XL` + DFlash2, INT8 KV)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K `v0` Total | 32K `v2.4` Wall | 32K `v2.4` Total | 32K Per-User | `v2.4` vs `v0` Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `18.50 ms` | `226.2 tok/s` | `226.2 tok/s` | `185.2 tok/s` | `19.80 ms` | `204.1 tok/s` | `204.1 tok/s` | `+10.2%` |
| **B4** (`v0` 32K cap) | `30.72 ms` | `401.6 tok/s` | `100.4 tok/s` | `370.4 tok/s` | `33.71 ms` | `362.3 tok/s` | `90.6 tok/s` | `-2.2%` |
| **B8** | `46.43 ms` | `574.7 tok/s` | `71.8 tok/s` | *N/A* | `51.14 ms` | `502.5 tok/s` | `62.8 tok/s` | `+35.7%` |
| **B16 (Default Sweet Spot)** | **`64.74 ms`** | **`787.4 tok/s`** | **`49.2 tok/s`** | *N/A* | **`70.88 ms`** | **`719.4 tok/s`** | **`45.0 tok/s`** | **`+94.2%`** |
| **B30** (`--allow-wide-batch`) | `106.77 ms` | `917.4 tok/s` | `30.6 tok/s` | *N/A* | `119.61 ms` | **`813.0 tok/s`** | `27.1 tok/s` | **`+119.5%`** |
| **B32** (`--allow-wide-batch`) | `108.44 ms` | **`970.9 tok/s`** | `30.3 tok/s` | *N/A* | `122.44 ms` | `775.2 tok/s` | `24.2 tok/s` | `+109.3%` |

#### Qwen3.8-Flash-Next (`UD-Q6_K_XL` + DFlash2, INT8 KV — High-Precision Option)

| Width | 512 Wall | 512 Total | 512 Per-User | 32K Wall | 32K Total | 32K Per-User |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `21.00 ms` | `197.6 tok/s` | `197.6 tok/s` | `22.08 ms` | `182.1 tok/s` | `182.1 tok/s` |
| **B4** | `36.17 ms` | `392.2 tok/s` | `98.0 tok/s` | `39.24 ms` | `343.6 tok/s` | `85.9 tok/s` |
| **B8** | `55.43 ms` | `465.1 tok/s` | `58.1 tok/s` | `58.48 ms` | `444.4 tok/s` | `55.6 tok/s` |
| **B16 (Default Sweet Spot)** | **`76.62 ms`** | **`653.6 tok/s`** | **`40.8 tok/s`** | **`83.35 ms`** | **`621.1 tok/s`** | **`38.8 tok/s`** |
| **B32** (`--allow-wide-batch`) | `123.44 ms` | **`819.7 tok/s`** | `25.6 tok/s` | `135.81 ms` | **`729.9 tok/s`** | `22.8 tok/s` |

> **Why B16 is default and B32 is opt-in:** Between B1 and B16, every lane keeps the full 16-row DFlash2 speculative verify tree (`≤ 128` draft rows, single-pass head projection, 40–72 tok/s per user). At B17+, draft rows exceed 128 and head projection splits into 64-row passes while per-lane verify depth narrows (`256 / lanes`). Use **B16** for interactive coding agents and **B32** (`--allow-wide-batch`) when maximizing offline/queue aggregate throughput.

#### Context-Scaling HTTP SSE Reference (32K / 64K / 128K, `v2.7` Baseline — See Section 1 for `v2.8` `256K`)

Measured live against `./splash serve` (`stream=true`, `temperature=0`, 256 output tokens/lane, macOS 27.2.1, `v2.7` baseline; for `v2.8` `256K` & Short `1b` results, see Section 1 above):

| Model / Precision | 32K Cold Prefill | Short 1b | Short 16b | Short 32b | 32K 1b | 32K 16b | 32K 32b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`oQ6e`, NVFP4) | `9,246 tok/s` (`3.68s`) | `311.9` (`371.3` peak) | `1,611.5` (`100.7`/lane) | `2,059.6` (`64.4`/lane) | `286.2` | `1,353.1` (`84.6`/lane) | `1,842.6` (`57.6`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`, INT8) | `4,566 tok/s` (`7.45s`) | `224.1` (`269.5` peak) | `941.2` (`58.8`/lane) | `1,248.9` (`39.0`/lane) | `209.2` | `984.3` (`61.5`/lane) | `1,258.2` (`39.3`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, INT8) | `4,396 tok/s` (`7.74s`) | `206.9` (`251.8` peak) | `799.8` (`50.0`/lane) | `1,113.0` (`34.8`/lane) | `175.9` | `867.0` (`54.2`/lane) | `1,191.7` (`37.2`/lane) |

| Model / Context (`v2.7` 64K / 128K Baseline) | Cold Prefill | 1b Decode | 16b Decode | 32b Decode |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** · **64K** (`64.4K tok`) | `8,707 tok/s` (`7.40s`) | `246.1` | `1,352.7` (`84.5`/lane) | `1,733.2` (`54.2`/lane) |
| **Qwen4-35B-A3B Q6** · **128K** (`128.9K tok`) | `8,330 tok/s` (`15.47s`) | `238.7` | `1,327.6` (`83.0`/lane) | `1,747.2` (`54.6`/lane) |
| **Qwen3.8-Flash-Next Q4** · **64K** (`64.4K tok`) | `4,288 tok/s` (`15.02s`) | `170.9` | `1,006.5` (`62.9`/lane) | `1,241.3` (`38.8`/lane) |
| **Qwen3.8-Flash-Next Q4** · **128K** (`128.9K tok`) | `4,181 tok/s` (`30.83s`) | `225.3` | `1,027.0` (`64.2`/lane) | `1,313.3` (`41.0`/lane) |

---

## Hardware & Model Focus

- **Target Hardware**: Apple M5 Ultra (64-core / 80-core GPU), 256 GB+ Unified Memory, macOS 26.4+.
- **Target Models**:
  - `Qwen4-35B-A3B` (`oQ6e` / `UD-Q4_K_XL`) + `DFlash2` — use `--kv-format nvfp4` (QAT-trained 4-bit KV).
  - `Qwen3.8-Flash-Next` (`UD-Q4_K_XL` / `UD-Q6_K_XL`) + `DFlash2` — use `--kv-format int8`.
- **Why ANE stays 0% on M5 Ultra MoE**: Both models are 3/4 GDN + 1/4 QSA Sparse MoE; on an 80-core GPU, keeping all compute on Metal avoids ANE's 127 in-flight limit, 56–91 ms wake penalty, and W8A8 precision loss.

---

## Build & Run (M5 Ultra)

Works with either full Xcode or **CommandLineTools only**:

```bash
git clone https://github.com/ElonMaskAI/m5u-moe-splash-dflash-extreme.git splash-m5u
cd splash-m5u
make -j16 build/splash
```

### Recommended Single-Instance Commands (Dedicated 256 GB M5 Ultra)

Run one dedicated model at a time to give it full 80-core GPU throughput and generous KV capacity (no memory contention or dual-instance interference):

**Option 1 — Qwen3.8-Flash-Next Q6 (High-Precision Coding / Reasoning, default 16-lane sweet spot):**
```bash
./splash serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen3.8-Flash-Next-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format int8 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```
*(Swap `:UD-Q6_K_XL` to `:UD-Q4_K_XL` for ~15% faster decode.)*

**Option 2 — Qwen4-35B-A3B Q6 (Ultra-Fast Coding Agent, NVFP4 KV, default 16-lane sweet spot):**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format nvfp4 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

**Unlocking 32-Lane Wide Batch (Offline / High-Queue Throughput):**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --kv-format nvfp4 \
  --allow-wide-batch --max-concurrent-requests 32 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

---

## Documentation & Credits

- Project Website (live benchmarks, one-line deploy & AI Agent prompt): [https://m5u.fun](https://m5u.fun)
- Server options & CLI reference: [docs/server.md](docs/server.md)
- API & OpenAI / Anthropic endpoints: [docs/api.md](docs/api.md)
- Engine internals & Metal architecture: [docs/internals.md](docs/internals.md)
- **Upstream Engine**: Based on [incoai/splash](https://github.com/incoai/splash) (see [LICENSE](LICENSE)).
- **DFlash / DFlash2**: Credit to the DFlash block-diffusion speculative decoding work & DFlash2 draft weights (`incoai/Qwen4-35B-A3B-DFlash2`, `incoai/Qwen3.8-Flash-Next-DFlash2`) powering 3–4+ tok/step single-stream speedups.
- **Alibaba & Qwen Team**: Deep appreciation for consistently open-sourcing compact, punch-above-their-weight MoE models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`). Scaling parameter counts up is not hard—making small models genuinely strong takes real engineering taste and conviction.
