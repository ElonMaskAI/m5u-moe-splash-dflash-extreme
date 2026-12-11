# Splash — Mac Studio M5 Ultra 256G MoE Edition (v2.7)

**English** | [简体中文](README_ZH.md)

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

### Core Highlights (v2.7 — 256K Full-Context & Single-Stream Extreme)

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

Measured with `decode-profile` (`--cycles 10`, greedy DFlash2, `fp32` GDN state, resident weights `--expert-memory off --ple-memory off`, macOS 27.2.1).

### 1. Prefill Throughput (v2.4)

| Model | Precision / KV | 512-tok Prefill | 32K Prefill |
| --- | --- | ---: | ---: |
| **Qwen4-35B-A3B** | `oQ6e` / `NVFP4` | `69.3 ms` (**7,394 tok/s**) | `3,479.7 ms` (**9,417 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q4_K_XL` / `INT8` | `156.4 ms` (**3,273 tok/s**) | `7,362.4 ms` (**4,451 tok/s**) |
| **Qwen3.8-Flash-Next** | `UD-Q6_K_XL` / `INT8` | `169.3 ms` (**3,025 tok/s**) | `7,569.8 ms` (**4,329 tok/s**) |

### 2. Decode: Upstream Splash + DFlash2 (`v0`) vs M5 Ultra Edition (`v2.4`)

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

### 3. Real Live HTTP SSE End-to-End Benchmarks (`v2.7`, `/v1/chat/completions`)

Measured live against `./splash serve` (`stream=true`, `temperature=0`, 256 output tokens/lane, macOS 27.2.1):

| Model / Precision | 32K Cold Prefill | Short 1b | Short 16b | Short 32b | 32K 1b | 32K 16b | 32K 32b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`oQ6e`, NVFP4) | `9,246 tok/s` (`3.68s`) | **`311.9`** (`371.3` peak) | **`1,611.5`** (`100.7`/lane) | **`2,059.6`** (`64.4`/lane) | **`286.2`** | **`1,353.1`** (`84.6`/lane) | **`1,842.6`** (`57.6`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`, INT8) | `4,566 tok/s` (`7.45s`) | **`224.1`** (`269.5` peak) | **`941.2`** (`58.8`/lane) | **`1,248.9`** (`39.0`/lane) | **`209.2`** | **`984.3`** (`61.5`/lane) | **`1,258.2`** (`39.3`/lane) |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, INT8) | `4,396 tok/s` (`7.74s`) | **`206.9`** (`251.8` peak) | **`799.8`** (`50.0`/lane) | **`1,113.0`** (`34.8`/lane) | `175.9` | **`867.0`** (`54.2`/lane) | **`1,191.7`** (`37.2`/lane) |

#### Ultra-Long Context Scaling (64K / 128K / 256K Live HTTP SSE — Near-Zero Decode Drop)

Measured on `./splash serve` (`v2.7`) with uncached Cold Prefill + shared long-context prefix & unique per-lane prompts (steady-state concurrent decode):

| Model / Context | Cold Prefill | 1b Decode | 16b Decode | 32b Decode |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** · **64K** (`64.4K tok`) | `8,707 tok/s` (`7.40s`) | **`246.1`** | **`1,352.7`** (`84.5`/lane) | **`1,733.2`** (`54.2`/lane) |
| **Qwen4-35B-A3B Q6** · **128K** (`128.9K tok`) | `8,330 tok/s` (`15.47s`) | **`238.7`** | **`1,327.6`** (`83.0`/lane) | **`1,747.2`** (`54.6`/lane) |
| **Qwen4-35B-A3B Q6** · **256K** (`249.7K tok`) | **`8,316 tok/s`** (`30.03s`) | **`238.7`** (`245.5` peak) | **`1,264.2`** (`79.0`/lane) | **`1,538.5`** (`48.1`/lane) |
| **Qwen3.8-Flash-Next Q4** · **64K** (`64.4K tok`) | `4,288 tok/s` (`15.02s`) | `170.9` | **`1,006.5`** (`62.9`/lane) | **`1,241.3`** (`38.8`/lane) |
| **Qwen3.8-Flash-Next Q4** · **128K** (`128.9K tok`) | `4,181 tok/s` (`30.83s`) | **`225.3`** | **`1,027.0`** (`64.2`/lane) | **`1,313.3`** (`41.0`/lane) |
| **Qwen3.8-Flash-Next Q4** · **256K** (`249.7K tok`) | **`4,206 tok/s`** (`59.36s`) | **`195.7`** (`237.9` peak) | **`1,083.9`** (`67.7`/lane) | **`1,226.5`** (`38.3`/lane) |
| **Qwen3.8-Flash-Next Q6** · **256K** (`249.7K tok`, `169.5 GiB` solo w/ 60 GiB PLE) | **`4,067 tok/s`** (`61.40s`) | **`160.3`** (`196.1` peak) | **`685.4`** (`42.8`/lane) | **`853.7`** (`26.7`/lane) |

#### v2.7 vs v2.6 Solo Full-Resource 256K A/B Verification (3,931-Section Diverse Benchmark, `--ple-memory off`)

Strict apples-to-apples paired A/B under 100% single-engine monopoly (`0` rival processes, `6.58 GiB` OS wired baseline, `--ple-memory off --expert-memory off --allow-wide-batch --max-concurrent-requests 32`, `249.7K` 3,931-section diverse HTTP prefix + `262,144`-tok `decode-profile`):

| Model (Wired RAM) | `256K` Cold Prefill (`v2.6 → v2.7`) | Short `1b` (`v2.6 → v2.7`) | `256K` `1b` (`v2.6 → v2.7`) | `256K` `16b` Steady (`v2.6 → v2.7`) | `256K` `32b` Steady (`v2.6 → v2.7`) | SSE Chunks / 256 tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** (`54.5 GiB`) | `8,002.9 →` **`8,315.7 tok/s`** (`31.20s → 30.03s`, **`+3.91%`**) | `307.7 →` **`311.9`** peak (**`+1.36%`**) | `223.9 →` **`232.1`** mean (**`+3.66%`**) | `1,101.3 → 1,067.6` (`B16` cost `-1.6%`) | `1,394.0 →` **`1,452.9`** (**`+4.23%`**) | `256.0 →` **`78.0`** (**`-69.5%`**) |
| **Qwen3.8-Flash-Next Q4** (`114.7 GiB`) | `3,958.2 →` **`4,206.1 tok/s`** (`63.08s → 59.36s`, **`+6.26%`**) | `212.0 →` **`224.1`** (`249.6 →` **`269.5`** peak, **`+7.98%`**) | `185.1 →` **`195.7`** (`220.6 →` **`237.9`** peak, **`+7.85%`**) | `781.7 →` **`814.3`** (**`+4.17%`**, win **`+7.00%`**) | `1,023.5 → 1,019.3` (parity) | `256.0 →` **`65.0`** (**`-74.6%`**) |
| **Qwen3.8-Flash-Next Q6** (`169.5 GiB`) | `3,842.3 →` **`4,066.5 tok/s`** (`64.98s → 61.40s`, **`+5.84%`**) | `203.4 →` **`206.9`** (`230.2 →` **`251.8`** peak, **`+9.39%`**) | `162.5 → 160.3` (`197.2 → 196.1` peak) | `653.2 →` **`685.4`** (**`+4.93%`**, win **`+5.64%`**) | `850.9 →` **`853.7`** (win **`+3.46%`**) | `256.0 →` **`70.3`** (**`-72.5%`**) |

- **Full `262,144`-Token `decode-profile` Prefill & Bitwise Exactness (`--lane-rows 8`)**: `Qwen4-35B-A3B Q6` prefill `7,976.6 →` **`8,301.5 tok/s` (`+4.07%`)**, `B1` `217.39 →` **`221.24 tok/s` (`+1.77%`, `13.43 → 13.23 ms` GPU)**, output digest `7c32e4c7e2c3e6b3` (**100% match**); `QFN Q4` prefill `4,016.0 →` **`4,288.6 tok/s` (`+6.79%`)**, `B1` GPU `20.56 →` **`20.14 ms` (`-2.04%`)**, output digest `9fcdd143e7dc7036` (**100% match** with `q8q_sparse` active); `QFN Q6` prefill `3,918.8 →` **`4,172.7 tok/s` (`+6.48%`)**.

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
