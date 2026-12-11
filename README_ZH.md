# Splash — Mac Studio M5 Ultra 256G MoE专版 (v2.7)

[English](README.md) | **简体中文**

[![官网](https://img.shields.io/badge/%E5%AE%98%E7%BD%91-m5u.fun-38bdf8.svg)](https://m5u.fun)
[![Platform](https://img.shields.io/badge/platform-Apple%20M5%20Ultra%20(80--Core)-black.svg)](#硬件与模型定位)
[![Models](https://img.shields.io/badge/MoE%20%2B%20DFlash2-Qwen4--35B--A3B%20%7C%20Qwen3.8--Flash--Next-0ea5e9.svg)](#实测性能apple-m5-ultra-80-核--256-gb)
[![English](https://img.shields.io/badge/English-README.md-2563eb.svg)](README.md)

> 🌐 **如果希望了解更多（完整实测数据、懒人一句话抄作业、给 AI Agent 的魔改提示词与 FAQ），请访问 [https://m5u.fun](https://m5u.fun)**

**基于 [incoai/splash](https://github.com/incoai/splash) 深度定制的高性能推理引擎分支——专为 Apple M5 Ultra（64/80 核 GPU、256 GB+ 统一内存）与稀疏 MoE + DFlash2 投机解码玩家打造。**

我们不做大而全的稠密模型妥协，也不迁就小显存笔记本。本仓库的每一项 Metal 4.0 标定、并发几何改造与可靠性加固，都只服务于一件事：**把 `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next` 在 M5 Ultra 上的吞吐、延迟与长期稳定性推到物理极限。**

> **作者写在前面**：开源与分享，才是 Agentic AI 时代最酷的精神。做这个项目的初衷很简单——就是想把踩过的坑、调出来的 Metal 4.0 优化和完整实测数据毫无保留地分享出来，帮更多手里有高端 Apple Silicon 的玩家真正把 AI 硬件资源用好用满，而不是像有些人只发一张跑分截图装X，却藏着掖着不告诉你到底怎么做的。Agentic AI 时代，这种“跑分不开源”的X，用 Gemini 的 Neon 熬两个通宵就给它突破了——全部源码、启动参数、实测数据全部公开，欢迎拿去直接用、随便改、一起把社区生态越做越强。

---

## 核心亮点（v2.7 — 256K 满上下文与单流极限版）

### 00. v2.7 256K 满上下文与单流极限突破（单流峰值飙至 `371.3 tok/s`，256K Cold Prefill 达 `8,316 / 4,206 / 4,067 tok/s`，256K 比特级零误差）
- **`q8q_sparse` INT8-Query TensorCore 稀疏注意力**（`sparse_attention.metal` / `PagedAttention.cpp`）：7.2K 历史长度以上启用对称 INT8 Query × INT8 KV `simdgroup_matrix` TensorCore QSA，在满 `262,144` token 下保持 `Qwen4 Q6`（`7c32e4c7e2c3e6b3`）与 `QFN Q4`（`9fcdd143e7dc7036`）**100% 比特级一致**。
- **`256K` BlockIndexer 全链路重构**（`block_indexer.metal` / `BlockIndexer.cpp`）：`block_indexer_score_tree16`（投机验证 DRAM 流量直降 `-50%`）、64 行 Prefill Indexer Tile（Key 复用翻倍 `2×`）、12-bit 两遍 `simd_ballot` 直方图 Top-K 选择（`4,096` 块扫描遍数减少 `4×`）与 `80u` Ultra 分片目标——单实例满常驻 `256K` Cold Prefill 提速至 `Qwen4-35B-A3B Q6` **`8,316 tok/s`（`30.0s`，`+3.9%`）**、`QFN Q4` **`4,206 tok/s`（`59.4s`，`+6.3%`，历史性破 60 秒）**、`QFN Q6` **`4,067 tok/s`（`61.4s`，`+5.8%`，满血 Q6 破 4,000 tok/s）**。
- **全量 30 个矩阵 PSO 压入 `16 KiB` 共享内存 + 单遍 `gate_up_m16` + MoE / `Q6_K` 减负**（`linear_gguf_matrix.metal` / `moe_gguf.metal` / `quant_formats.h`）：将 `HyperMix` 统一收进 `16,384 B` `MatrixShared`（256/320 线程跨流 8 列）、单遍 `gguf_matrix_gate_up_m16`、MoE 单栅栏 `finish_partitions` + 动态 8 行 `matmul2d` 收缩、栈内联 `BufferList`，以及 `Q6_K` `4 B` 精准元数据加载（`-80%`）——单流峰值推高至 `Qwen4 Q6` **`371.3 tok/s`**、`QFN Q4` **短上下文 `269.5 tok/s` / `256K` `237.9 tok/s`**（`+8.0% / +7.9%`）、`QFN Q6` **`251.8 tok/s`**（`+9.4%`）。
- **零开销 Host 与服务端打磨**：8 行注意力 Tile 提示词切分对齐（`Scheduler.cpp`）、GPU 谓词化 `state_copy_if_retained`、`QOS_CLASS_USER_INTERACTIVE` 实时线程优先级、`MetalBackend` 显存采样周期缓存、`flock` 跨进程 GPU 校准锁，以及 `CallbackStreamer` 单步 SSE 聚合刷流（SSE chunk 数直降 `-70% ~ -75%`）。

### 0. v2.6 单流极速突破（单流飙破 `306.3 tok/s`，16b 达 `1,611.5 tok/s`，256K 16b 达 `1,264.2 / 1,083.9 tok/s`）
- **稠密投影破 16 KiB 占用率悬崖**（`linear_gguf_matrix.metal`）：将共享内存从 `17,412 B` 压至 `16,384 B`（`project_hyper_mix` 保持独立 struct 防冲突），单步覆盖 362–429 次稠密投影，100% 比特精确。
- **DFlash2 草稿权重升级 `AF8G64`**（`DraftCheckpoint.cpp` / `GgufPreparation.cpp` / `RuntimeArenas.cpp`）：256 GB 内存仅多占 ~150–200 MB，消除 4-bit 量化失真，显著拉升单流投机接受率。
- **消除 Live HTTP 50% 步进的 8–10 MB CPU `memcpy`**（`Runtime.cpp`）：改用 GPU `state_copy` 并在预热期编译，单流提交路径彻底去阻塞。
- **B1 专项标定 + 256K 对数成本封顶 + SSE 批刷**：`matrixSplits` 计入 fp32 partial 流量、MoE `M8` 池化专家校准、B1 32K+ `sparseMinSplits=32`、`StepCosts` PAVA 单调平滑与 32K 以上对数封顶、以及 Python SSE 批刷减系统调用。

### 1. 默认 16 并发黄金甜区 + `--allow-wide-batch` 按需解锁 32 并发
- `--max-concurrent-requests` **默认值为 `16`（默认上限 `16`）**，单步打包行数提升至 **`256`**（`16 × 16`），1–16 路每一路都完整保留 **16 行 DFlash2 投机验证树**，单路流畅度维持 **40–72 tok/s**。
- 面向批量/多 Agent 离线任务，可显式传入 **`--allow-wide-batch --max-concurrent-requests 32`** 解锁 17–32 路宽批次（真实 HTTP 总吞吐最高达 **2,059.6 tok/s**）。
- 全量 11 个 Metal 解码核（33 处绑定点）迁移至 **`AddressTable`**，彻底突破 Metal 31 个内联 buffer 绑定上限。

### 2. Apple M5 Ultra 80 核 Metal 4.0 深度优化
- **64/80 核专属标定**：静态确定性带宽锚点（消除双实例启动抢占导致的漂移），拒绝稠密模型式的 ANE 分流干扰。
- **Batch-Aware 稀疏注意力切分**：高并发下自动缩减 Ultra `sparseMinSplits`（B1=64 → B16=8），将 B16×16 下的 fp32 partial 写回/归约流量压缩 **8 倍**，32K B16 单步耗时再降 **3.4%–5.8%**。
- **DFlash2 草稿链专项调优**：
  - 修复 80 核下 `DraftSelector::shards` 在 B1 暴涨至 16 片的冗余开销（封顶 4 片）；
  - 消除 `DraftAttention` 在 B10→B11 的线程组悬崖；
  - `DFlashDraft::addDecode` 切入 `draftDecodeLinear()` 消除 9–16 路悬崖，17–32 路词表头自动按 64 行 decode tile 分段。
- **免完整 Xcode 编译**：内置 `dev/tools/metal_shim.py` + `SPLASH_MSL_BUNDLE_V1` 运行时 Metal 4.0 编译支持，仅安装 CommandLineTools 即可编译运行。

### 3. 生产级可靠性加固
- **根治 B32 32 位移位 UB**（`Sampling.cpp`）：修复 `lanes == 32` 时 `(1u << 32) - 1 == 0` 导致跳过 greedy argmax 的致命 Bug，B32 吞吐暴涨 **2.15×–2.52×** 满血恢复。
- **修复非 2 幂批宽静默退化**（`Bootstrap.mm`）：1–16 路甜区内所有宽度均执行完整 GPU warmup 与 `StepCosts` 测量，彻底杜绝 B3/B5–B7/B9–B15 静默回退到 8 行验证。
- **原子化 HTTP/1.1 Keep-Alive 预留**（`server/connections.py`）：消除并发响应突破 50% 空闲上限的 TOCTOU 竞态，高负载下优先回收空闲连接避免 503。
- **零拷贝 `memoryview` 语法掩码**、**RAII `CommandGraph::reset()`**、**`PipelineHandle` 后端归属校验**、**持久缓存带超时关闭**（`SlotFile::Operation::waitUntil`）、**磁盘淘汰失败账本回滚**及 **macOS 桌面端附件误删防护**（`Chats.swift`）。

---

## 实测性能（Apple M5 Ultra 80 核 / 256 GB）

测试环境：Apple M5 Ultra（80-Core GPU / 256 GB），macOS 27.2.1，`decode-profile`（`--cycles 10`，DFlash2 贪心解码，权重全常驻 `--expert-memory off --ple-memory off`）。

### 1. Prefill 实测吞吐（v2.4）

| 模型权重 | 精度 / KV 格式 | 512 短上下文 Prefill | 32K 长上下文 Prefill |
| --- | --- | ---: | ---: |
| **Qwen4-35B-A3B** | `oQ6e` / `NVFP4` | `69.3 ms`（**7,394 tok/s**） | `3,479.7 ms`（**9,417 tok/s**） |
| **Qwen3.8-Flash-Next** | `UD-Q4_K_XL` / `INT8` | `156.4 ms`（**3,273 tok/s**） | `7,362.4 ms`（**4,451 tok/s**） |
| **Qwen3.8-Flash-Next** | `UD-Q6_K_XL` / `INT8` | `169.3 ms`（**3,025 tok/s**） | `7,569.8 ms`（**4,329 tok/s**） |

### 2. Decode 实测对比：原版 Splash + DFlash2（`v0`） vs M5 Ultra 专版（`v2.4`）

#### A. Qwen4-35B-A3B（`oQ6e` + DFlash2，NVFP4 KV）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 原版 `v0` | 32K `v2.4` 耗时 | 32K **总吞吐** | 32K **单路速度** | 对比 `v0` 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `11.83 ms` | `267.4 tok/s` | `267.4 tok/s` | `210.1 tok/s` | `12.63 ms` | `190.1 tok/s` | `190.1 tok/s` | — |
| **B4** | `18.25 ms` | `588.2 tok/s` | `147.1 tok/s` | `512.8 tok/s` | `20.52 ms` | `537.6 tok/s` | `134.4 tok/s` | `+4.8%` |
| **B8**（`v0` 上限） | `26.93 ms` | `833.3 tok/s` | `104.2 tok/s` | `662.3 tok/s` | `29.89 ms` | `675.7 tok/s` | `84.5 tok/s` | `+2.0%` |
| **B16（默认甜区）** | **`38.85 ms`** | **`1,149.4 tok/s`** | **`71.8 tok/s`** | *不支持* | **`42.39 ms`** | **`980.4 tok/s`** | **`61.3 tok/s`** | **`+48.0%`** |
| **B31**（`--allow-wide-batch`） | `65.75 ms` | **`1,408.5 tok/s`** | `45.4 tok/s` | *不支持* | `73.35 ms` | `1,149.4 tok/s` | `37.1 tok/s` | `+73.5%` |
| **B32**（`--allow-wide-batch`） | `65.86 ms` | **`1,315.8 tok/s`** | `41.1 tok/s` | *不支持* | `73.98 ms` | **`1,219.5 tok/s`** | `38.1 tok/s` | **`+84.1%`** |

#### B. Qwen3.8-Flash-Next（`UD-Q4_K_XL` + DFlash2，INT8 KV）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 原版 `v0` | 32K `v2.4` 耗时 | 32K **总吞吐** | 32K **单路速度** | 对比 `v0` 上限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `18.50 ms` | `226.2 tok/s` | `226.2 tok/s` | `185.2 tok/s` | `19.80 ms` | `204.1 tok/s` | `204.1 tok/s` | `+10.2%` |
| **B4**（`v0` 32K 上限） | `30.72 ms` | `401.6 tok/s` | `100.4 tok/s` | `370.4 tok/s` | `33.71 ms` | `362.3 tok/s` | `90.6 tok/s` | `-2.2%` |
| **B8** | `46.43 ms` | `574.7 tok/s` | `71.8 tok/s` | *不支持* | `51.14 ms` | `502.5 tok/s` | `62.8 tok/s` | `+35.7%` |
| **B16（默认甜区）** | **`64.74 ms`** | **`787.4 tok/s`** | **`49.2 tok/s`** | *不支持* | **`70.88 ms`** | **`719.4 tok/s`** | **`45.0 tok/s`** | **`+94.2%`** |
| **B30**（`--allow-wide-batch`） | `106.77 ms` | `917.4 tok/s` | `30.6 tok/s` | *不支持* | `119.61 ms` | **`813.0 tok/s`** | `27.1 tok/s` | **`+119.5%`** |
| **B32**（`--allow-wide-batch`） | `108.44 ms` | **`970.9 tok/s`** | `30.3 tok/s` | *不支持* | `122.44 ms` | `775.2 tok/s` | `24.2 tok/s` | `+109.3%` |

#### C. Qwen3.8-Flash-Next（`UD-Q6_K_XL` + DFlash2，INT8 KV — 满血 Q6 精度）

| 并发宽度 | 512 单步耗时 | 512 **总吞吐** | 512 **单路速度** | 32K 单步耗时 | 32K **总吞吐** | 32K **单路速度** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | `21.00 ms` | `197.6 tok/s` | `197.6 tok/s` | `22.08 ms` | `182.1 tok/s` | `182.1 tok/s` |
| **B4** | `36.17 ms` | `392.2 tok/s` | `98.0 tok/s` | `39.24 ms` | `343.6 tok/s` | `85.9 tok/s` |
| **B8** | `55.43 ms` | `465.1 tok/s` | `58.1 tok/s` | `58.48 ms` | `444.4 tok/s` | `55.6 tok/s` |
| **B16（默认甜区）** | **`76.62 ms`** | **`653.6 tok/s`** | **`40.8 tok/s`** | **`83.35 ms`** | **`621.1 tok/s`** | **`38.8 tok/s`** |
| **B32**（`--allow-wide-batch`） | `123.44 ms` | **`819.7 tok/s`** | `25.6 tok/s` | `135.81 ms` | **`729.9 tok/s`** | `22.8 tok/s` |

> **如何选择并发档位**：
> - **日常 Coding Agent / 交互对话**：直接用**默认 16 并发**，单路 40–72 tok/s、单步延迟低且吃满 16 行投机深度；
> - **高并发离线批量 / 多 Agent 满载压测**：加上 `--allow-wide-batch --max-concurrent-requests 32`，总吞吐再拉升 +23% ~ +25%。

### 3. 真实 HTTP SSE 端到端实测（`v2.7`，直连 `./splash serve` `/v1/chat/completions`）

实测条件：`stream=true`、`temperature=0`、每路生成 256 tokens、macOS 27.2.1，权重全常驻单实例独占：

| 模型 / 精度 | 32K Cold Prefill | 短上下文 1b | 短上下文 16b | 短上下文 32b | 32K 1b | 32K 16b | 32K 32b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B** (`oQ6e`, NVFP4) | `9,246 tok/s` (`3.68s`) | **`311.9`** (`371.3` 峰值) | **`1,611.5`** (`100.7`/路) | **`2,059.6`** (`64.4`/路) | **`286.2`** | **`1,353.1`** (`84.6`/路) | **`1,842.6`** (`57.6`/路) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`, INT8) | `4,566 tok/s` (`7.45s`) | **`224.1`** (`269.5` 峰值) | **`941.2`** (`58.8`/路) | **`1,248.9`** (`39.0`/路) | **`209.2`** | **`984.3`** (`61.5`/路) | **`1,258.2`** (`39.3`/路) |
| **Qwen3.8-Flash-Next** (`UD-Q6_K_XL`, INT8) | `4,396 tok/s` (`7.74s`) | **`206.9`** (`251.8` 峰值) | **`799.8`** (`50.0`/路) | **`1,113.0`** (`34.8`/路) | `175.9` | **`867.0`** (`54.2`/路) | **`1,191.7`** (`37.2`/路) |

#### 超长上下文实测（64K / 128K / 256K 真实 HTTP SSE — 几乎零衰减）

口径说明（`v2.7`）：Cold Prefill 为无缓存冷启动实测；并发 Decode 为“共享长文档前缀 + 每路独立提问”的稳态吞吐实测（3/4 GDN O(1) 状态 + 1/4 QSA 稀疏注意力，从 32K 拉满至 256K 几乎零衰减）：

| 模型 / 上下文 | Cold Prefill | 1b 单流 | 16b 并发 | 32b 并发 |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** · **64K** (`64.4K tok`) | `8,707 tok/s` (`7.40s`) | **`246.1`** | **`1,352.7`** (`84.5`/路) | **`1,733.2`** (`54.2`/路) |
| **Qwen4-35B-A3B Q6** · **128K** (`128.9K tok`) | `8,330 tok/s` (`15.47s`) | **`238.7`** | **`1,327.6`** (`83.0`/路) | **`1,747.2`** (`54.6`/路) |
| **Qwen4-35B-A3B Q6** · **256K** (`249.7K tok`) | **`8,316 tok/s`** (`30.03s`) | **`238.7`** (`245.5` 峰值) | **`1,264.2`** (`79.0`/路) | **`1,538.5`** (`48.1`/路) |
| **Qwen3.8-Flash-Next Q4** · **64K** (`64.4K tok`) | `4,288 tok/s` (`15.02s`) | `170.9` | **`1,006.5`** (`62.9`/路) | **`1,241.3`** (`38.8`/路) |
| **Qwen3.8-Flash-Next Q4** · **128K** (`128.9K tok`) | `4,181 tok/s` (`30.83s`) | **`225.3`** | **`1,027.0`** (`64.2`/路) | **`1,313.3`** (`41.0`/路) |
| **Qwen3.8-Flash-Next Q4** · **256K** (`249.7K tok`) | **`4,206 tok/s`** (`59.36s`) | **`195.7`** (`237.9` 峰值) | **`1,083.9`** (`67.7`/路) | **`1,226.5`** (`38.3`/路) |
| **Qwen3.8-Flash-Next Q6** · **256K** (`249.7K tok`，`169.5 GiB` 含 60 GiB PLE 全常驻) | **`4,067 tok/s`** (`61.40s`) | **`160.3`** (`196.1` 峰值) | **`685.4`** (`42.8`/路) | **`853.7`** (`26.7`/路) |

#### v2.7 vs v2.6 单实例独占满资源 256K A/B 对照实测（3,931 节高多样性基准，`--ple-memory off`）

严格同口径单实例整机独占 A/B 对照（`0` 竞争进程、系统基线 Wired 仅 `6.58 GiB`、`--ple-memory off --expert-memory off --allow-wide-batch --max-concurrent-requests 32`、60 GiB PLE 表 100% 驻留内存，`249.7K` 3,931 节高多样性长文档 HTTP SSE + `262,144` token `decode-profile`）：

| 模型（常驻 Wired RAM） | `256K` Cold Prefill (`v2.6 → v2.7`) | 短上下文 `1b` (`v2.6 → v2.7`) | `256K` `1b` (`v2.6 → v2.7`) | `256K` `16b` 稳态 (`v2.6 → v2.7`) | `256K` `32b` 稳态 (`v2.6 → v2.7`) | SSE Chunks / 256 tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B Q6** (`54.5 GiB`) | `8,002.9 →` **`8,315.7 tok/s`** (`31.20s → 30.03s`, **`+3.91%`**) | `307.7 →` **`311.9`** 峰值 (**`+1.36%`**) | `223.9 →` **`232.1`** 均值 (**`+3.66%`**) | `1,101.3 → 1,067.6` (`B16` 成本 `-1.6%`) | `1,394.0 →` **`1,452.9`** (**`+4.23%`**) | `256.0 →` **`78.0`** (**`-69.5%`**) |
| **Qwen3.8-Flash-Next Q4** (`114.7 GiB`) | `3,958.2 →` **`4,206.1 tok/s`** (`63.08s → 59.36s`, **`+6.26%`**) | `212.0 →` **`224.1`** (`249.6 →` **`269.5`** 峰值, **`+7.98%`**) | `185.1 →` **`195.7`** (`220.6 →` **`237.9`** 峰值, **`+7.85%`**) | `781.7 →` **`814.3`** (**`+4.17%`**, 窗口 **`+7.00%`**) | `1,023.5 → 1,019.3` (持平) | `256.0 →` **`65.0`** (**`-74.6%`**) |
| **Qwen3.8-Flash-Next Q6** (`169.5 GiB`) | `3,842.3 →` **`4,066.5 tok/s`** (`64.98s → 61.40s`, **`+5.84%`**) | `203.4 →` **`206.9`** (`230.2 →` **`251.8`** 峰值, **`+9.39%`**) | `162.5 → 160.3` (`197.2 → 196.1` 峰值) | `653.2 →` **`685.4`** (**`+4.93%`**, 窗口 **`+5.64%`**) | `850.9 →` **`853.7`** (窗口 **`+3.46%`**) | `256.0 →` **`70.3`** (**`-72.5%`**) |

- **满 `262,144` Token `decode-profile` Prefill 与比特级一致性校验（`--lane-rows 8`）**：`Qwen4-35B-A3B Q6` Prefill `7,976.6 →` **`8,301.5 tok/s`（`+4.07%`）**，`B1` `217.39 →` **`221.24 tok/s`（`+1.77%`，GPU `13.43 → 13.23 ms`）**，输出摘要 `7c32e4c7e2c3e6b3`（**100% 一致**）；`QFN Q4` Prefill `4,016.0 →` **`4,288.6 tok/s`（`+6.79%`）**，`B1` GPU `20.56 →` **`20.14 ms`（`-2.04%`）**，开启 `q8q_sparse` 下输出摘要 `9fcdd143e7dc7036`（**100% 一致**）；`QFN Q6` Prefill `3,918.8 →` **`4,172.7 tok/s`（`+6.48%`）**。

---

## 硬件与模型定位

- **目标硬件**：Apple M5 Ultra（64 核 / 80 核 GPU）、256 GB+ 统一内存、macOS 26.4+。
- **推荐双模型组合**：
  - **`Qwen4-35B-A3B` (`oQ6e` / `UD-Q4_K_XL`) + DFlash2**：推荐开启 `--kv-format nvfp4`（原生 QAT 训练格式，KV 显存减半）。
  - **`Qwen3.8-Flash-Next` (`UD-Q4_K_XL` / `UD-Q6_K_XL`) + DFlash2**：使用 `--kv-format int8`。
- **关于 ANE = 0%**：两款模型均为 3/4 GDN + 1/4 QSA 稀疏 MoE，在 80 核 GPU 上纯 Metal 执行反而是物理最优（无 ANE 127 并发上限、56–91 ms 唤醒惩罚与 W8A8 精度损失）。

---

## 编译与启动

同时兼容完整 Xcode 与 **仅 CommandLineTools** 环境：

```bash
git clone https://github.com/ElonMaskAI/m5u-moe-splash-dflash-extreme.git splash-m5u
cd splash-m5u
make -j16 build/splash
```

### 256 GB M5 Ultra 单实例独占推荐配置

推荐单实例独占 80 核 GPU 与 256 GB 统一内存（零资源抢占，权重全常驻，吃满长上下文 KV 空间）：

**方案 1 — Qwen3.8-Flash-Next Q6（满血高精度代码与推理，默认 16 路甜区）：**
```bash
./splash serve \
  --model unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen3.8-Flash-Next-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format int8 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```
*（追求极致速度可将 `:UD-Q6_K_XL` 换为 `:UD-Q4_K_XL`，Decode 再快约 15%。）*

**方案 2 — Qwen4-35B-A3B Q6（超高速日常 Agent，NVFP4 KV，默认 16 路甜区）：**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --draft-model incoai/Qwen4-35B-A3B-DFlash2 \
  --host 127.0.0.1 --port 8000 \
  --kv-format nvfp4 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

**开启 32 路宽批次（极限总吞吐）：**
```bash
./splash serve \
  --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K_XL \
  --kv-format nvfp4 \
  --allow-wide-batch --max-concurrent-requests 32 \
  --max-cache-disk 0 \
  --ple-memory off --expert-memory off --idle-release off
```

---

## 文档与致谢

- 项目官网（完整实测数据、懒人一句话抄作业、AI Agent 魔改提示词）：[https://m5u.fun](https://m5u.fun)
- 服务端参数参考：[docs/server.md](docs/server.md)
- OpenAI / Anthropic 接口说明：[docs/api.md](docs/api.md)
- 引擎内部架构：[docs/internals.md](docs/internals.md)
- **上游引擎**：致谢 [incoai/splash](https://github.com/incoai/splash)（详见 [LICENSE](LICENSE)）。
- **DFlash / DFlash2**：致谢 DFlash 块扩散投机解码技术与 DFlash2 草稿权重（`incoai/Qwen4-35B-A3B-DFlash2`、`incoai/Qwen3.8-Flash-Next-DFlash2`），让单流交互实现单步 3–4+ token 的极速体验。
- **阿里巴巴与 Qwen 团队**：特别致敬阿里巴巴与 Qwen 团队的持续付出与开源分享——把参数做大并不难，堆料就是了，但把小尺寸 MoE（`Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`）做得既小而美又能打，真正考验团队的实力与认知。
