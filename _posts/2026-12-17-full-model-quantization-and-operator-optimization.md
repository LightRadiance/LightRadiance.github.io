---
layout: post
title: "Full Model Quantization and Operator Optimization"
date: 2026-12-17
description: "Qwen3-8B 全模型离线 W8A16 量化与算子优化"
tags: [AI Infra]
---

在 [**More Analysis of CUDA Graph and LMHead Quantization**]({% post_url 2026-12-06-more-analysis-of-cuda-graph-and-lmhead-quantization %}) 中，我们尝试对 LMHead 进行了 W8A16 量化，但存在三种局限性: **(1)量化实现很粗糙，同时加载 BF16 与 INT8 两种精度的权重，并没有体现量化所带来的显存空间收益; (2)只针对 LMHead 一个组件进行量化，整体收益实在有限; (3)模型 size 太小，过于 toy。**

因此在本篇中，我们进行全模型离线量化，并做了一些更细致的算子优化，来直观感受量化收益。

## 1. 实验设置

各评测共有的实验条件如下表所示。

| 项目 | 内容 |
| --- | --- |
| 推理框架 | Nano vLLM |
| 对比路径 | BF16（F.linear，cuBLAS Tensor Core） vs 离线 W8A16（Triton 融合反量化 kernel） |
| 模型 | Qwen3-8B |
| 显卡 | 单张 RTX 4090（24564 MiB，显存带宽约 1008 GB/s） |
| 软件环境 | PyTorch 2.8.0+cu128、Triton 3.4.0、FlashAttention 2.8.3 |
| 性能分析工具 | Nsight Systems / Nsight Compute |
| 解码策略 | 近 greedy（temperature=$$1e^{-4}$$） |
| 随机种子 | seed=0（用于 ShareGPT 抽样与 GSM8K few-shot 选取） |
| 计时方式 | 预热 1 轮，计时 3 轮取中位数 |
| CUDA Graph | 开启 |

各评测项的设置与核心指标分别如下：

**显存与 KV Cache 容量**： BF16 / W8A16 配置下，对比磁盘体积、静态权重显存、`num_kvcache_blocks` 及最大 2048-token 并发序列数。

**单算子基准**：选取 `gate_up_proj (N=24576, K=4096)` 与 `down_proj (N=4096, K=12288)` 两个线性层，在 m = 1 ~ 16384 范围对比耗时与有效带宽（INT8 权重字节数 / 耗时）。**这里 m 指一次矩阵乘的 token 行数**：Prefill 时为 batch × prompt_len（整个 prompt 并行计算），Decode 时即为 batch（每步每序列只生成 1 个 token），后文统一沿用这一记法。

**固定 Batch 扫描**：固定输入 128 tokens、输出 32 tokens，忽略 EOS，扫描 batch = 1 ~ 256，记录 Prefill / Decode 耗时与 Decode 吞吐。

**ShareGPT 真实负载**：从 ShareGPT 抽样 150 条真实对话同时输入推理引擎（输入过滤 16~1024 tokens），max_tokens=512，自然触发 EOS，统计总耗时与 output 吞吐。

**GSM8K 精度评测**：5-shot，测试集前 250 题，统计 strict-match 与 flexible-extract 准确率，验证量化是否损失精度。

## 2. 初版离线 W8A16 评测

### 2.1 实现思路

初版方案包含三个要点：

- **离线量化，启动直装 INT8**：通过离线脚本将各线性层权重按输出通道对称量化为 **INT8 + weight_scale (FP32)** 存盘。推理启动时 GPU 直接分配 INT8 权重，不经过「先加载 BF16 再释放」的流程，避免显存碎片。
- **量化范围**：覆盖 `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj` 与 `lm_head`; `embed_tokens` 保持 BF16 查表。
- **Prefill / Decode 分流**：小 batch（Decode，带宽受限）走 Triton 融合反量化 kernel；大 token（Prefill，计算受限）按层临时把 INT8 反量化回 BF16 后走 cuBLAS，分流阈值 **dequant_threshold = 64**。最开始产生分流想法是因为考虑到 Prefill 以及大 batch 的 Decode 属于 Compute-Bound，而 cuBLAS 可能对矩阵计算优化更好，所以设计了一条"反量化 + cuBLAS"通道。

### 2.2 实验结果

#### 显存与并发 

收益非常直接，权重显存接近减半，释放的空间全部转化为 KV Cache。

| 指标 | BF16 | 初版 W8A16 | 变化 |
| --- | ---: | ---: | ---: |
| 磁盘模型体积 | 16.0 GB | 8.3 GB | -48.1% |
| GPU 静态权重显存 | 15,622.6 MiB | 8,411.0 MiB | -46.2% |
| `num_kvcache_blocks` | 86 | 283 | **3.29×** |
| 最大 2048-token 并发序列数 | 10 | 35 | **3.50×** |

#### 单算子基准

`gate_up_proj` 的有效带宽不足峰值一半。

| m | BF16 (us) | 初版 W8A16 (us) | 加速比 | 有效带宽 (GB/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 215.76 | 209.80 | 1.03× | **480（峰值 47.6%）** |
| 32 | 235.27 | 215.43 | 1.09× | 469 |
| 64 | 253.67 | 221.14 | 1.15× | 460 |
| 128 | 280.49 | 324.87 | 0.86× | — |

#### 固定 Batch 

小中 batch 的 Decode 提速只有 10%~14%，且 batch=128 时加速比急剧下降。

| Batch | BF16 Decode (ms) | 初版 W8A16 Decode (ms) | 加速比 | BF16 Prefill (ms) | 初版 W8A16 Prefill (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.22 | 16.46 | 1.11× | 114.30 | 140.92 |
| 16 | 19.52 | 17.20 | 1.13× | 182.12 | 231.33 |
| 32 | 20.58 | 18.73 | 1.10× | 364.93 | 412.00 |
| 64 | 22.46 | 21.84 | 1.03× | 719.02 | 770.65 |
| 128 | 24.35 | **84.22** | **0.29×** | 976.78 | 1502.45 |

#### ShareGPT 真实负载

output 吞吐仅提升 **1.9%**，远不及预期。

| 模式 | 总耗时 (s) | Output 吞吐 (tok/s) | Total 吞吐 (tok/s) | 相对 BF16 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 72.11 | 1,065.05 | 1,677.49 | 1.00× |
| 初版 W8A16 | 70.74 | 1,085.64 | 1,709.93 | +1.9% |


#### GSM8K 精度评测

量化前后准确率基本持平。

| 模式 | strict-match | flexible-extract |
| --- | ---: | ---: |
| BF16 | 91.2% | 92.0% |
| 初版 W8A16 | 92.4% | 92.8% |

### 2.3 现象分析

通过对实验结果进行分析，可以发现问题主要集中在两方面：

1. **batch=128 性能下降**。分流阈值设为 64，batch=128 的 Decode 进入cuBLAS路径，这意味着每步都要将 8 GB INT8 权重转成 16 GB BF16 写回显存再供 cuBLAS 读取。
2. **加速比整体偏低**。初版 kernel 使用单一固定 tile，m=1 也强行 pad 到 BLOCK_M=16 走 `tl.dot`，产生无效计算；同时没有开启 **num_stages** 软件流水线和 L2 Swizzling，访存延迟无法隐藏，有效带宽偏低。同样的问题在 [**More Analysis of CUDA Graph and LMHead Quantization**]({% post_url 2026-12-06-more-analysis-of-cuda-graph-and-lmhead-quantization %}) 其实已经遇到过，在 kernel 设计中，一种参数往往无法覆盖所有工况。

### 2.4 改进与复测

#### 改进

第二版做了以下优化：

- **分流阈值从 64 提升至 512**，让 Decode 都留在融合路径上，不再走较慢的 cuBLAS；
- **m=1 专用 GEMV kernel**：去掉 BLOCK_M=16 的 padding，沿大 BLOCK_K 连续向量化加载 INT8 权重，在寄存器内直接 `tl.sum` 归约，配合流水线深度**num_stages=3**；
- **m≥2 GEMM kernel 使用 Autotune 与 L2 Swizzling**，按 m 所在桶缓存最优 tile 配置，CUDA Graph 录制/回放零开销。

这里出现了两个之前从未提到过的概念，额外解释一下。

**Autotune**：Triton 提供的自动调优机制。kernel 中的 `BLOCK_M/N/K`、`num_warps`、`num_stages` 等参数没有通用最优解，autotune 会在首次遇到某种负载形态时把候选配置全部实测一遍，选出最快的一组并缓存，之后同形态调用直接复用。本项目按 **(m_bucket, n, k)** 作为缓存键，让不同层形状、不同 m 桶各自独立调优，CUDA Graph 回放时不再产生额外开销。

**L2 Swizzling**：一种 CTA 执行顺序的重排技术。默认按行展开时，相邻执行的 CTA 各读不同的权重块，大权重反复从 DRAM 读取；swizzling 通过 `group_m` 把 pid → tile 的映射改为按列分组推进，让相邻执行的 CTA 共享同一块 W，从而提高 L2 命中率。它只改变任务分配方式，不改变 CTA 总数和计算内容。小 m 时组内只有 1~2 个 tile，收益主要在大 m 的 Prefill 中体现。

<figure>
  <img src="{{ '/assets/images/full-model-quantization-and-operator-optimization/swizzle_concept.png' | relative_url }}" alt="默认按行展开与 group_m=2 按列分组推进的 CTA 执行顺序对比" loading="lazy">
  <figcaption>图 1　CTA 执行顺序对比：默认按行展开（左），W 每列块只读一次就换走；group_m=2 按列分组（右），每组共享同一块 W 并连续复用 2 次</figcaption>
</figure>

#### 复测

复测整体效果如下表所示，两处瓶颈均得到明显改善，果然还得是特化路径调优。

| 指标 | 初版 | 改进版 |
| --- | ---: | ---: |
| gate_up_proj 有效带宽 (GB/s) | 480 | **810~832（峰值 82.6%）** |
| 小中 batch decode 加速比 | 1.10×~1.14× | **1.67×~1.74×** |
| batch=128 decode 耗时 (ms) | 84.22 | **28.70** |
| ShareGPT output 吞吐提升 | +1.9% | **+55.9%** |

单算子详细对照如下，`gate_up_proj` 在 m=1~128 全面提速。


| m | BF16(us) | 初版 W8A16 | 改进版 W8A16 | 改进版加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 215.76 | 209.80 | 124.23 | 1.74× |
| 4 | 219.93 | 210.25 | 132.73 | 1.66× |
| 16 | 222.25 | 211.99 | 139.10 | 1.60× |
| 32 | 235.27 | 215.43 | 121.28 | 1.94× |
| 64 | 253.67 | 221.14 | 156.61 | 1.62× |
| 128 | 280.49 | 324.87 | 248.26 | 1.13× |


固定 Batch Decode 的完整对照如下：

| batch | BF16(ms) | 初版 W8A16 | 改进版 W8A16 | 改进版加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.22 | 16.46 | 10.48 | 1.74× |
| 4 | 19.04 | 16.68 | 11.05 | 1.72× |
| 8 | 19.12 | 16.78 | 11.12 | 1.72× |
| 16 | 19.52 | 17.20 | 11.50 | 1.70× |
| 32 | 20.58 | 18.73 | 12.32 | 1.67× |
| 64 | 22.46 | 21.84 | 24.59 | 0.91× |
| 128 | 24.35 | 84.22 | 28.70 | 0.85× |

ShareGPT 真实负载对照：

| 模式 | 总耗时 (s) | Output 吞吐 (tok/s) | Total 吞吐 (tok/s) | 相对 BF16 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 72.11 | 1,065.05 | 1,677.49 | 1.00× |
| 初版 W8A16 | 70.74 | 1,085.64 | 1,709.93 | +1.9% |
| 改进版 W8A16 | **46.26** | **1,660.15** | **2,614.81** | **+55.9%** |

GSM8K 精度复验：

| 模式 | strict-match | flexible-extract |
| --- | ---: | ---: |
| BF16 | 91.2% | 92.0% |
| 初版 W8A16 | 92.4% | 92.8% |
| 改进版 W8A16 | 92.0% | 92.4% |

各版本均保持精度无损。

<figure>
  <img src="{{ '/assets/images/full-model-quantization-and-operator-optimization/gateup_bandwidth.png' | relative_url }}" alt="gate_up_proj 初版与终版有效带宽对比" loading="lazy">
  <figcaption>图 2　gate_up_proj 有效带宽：初版固定 tile 约 480 GB/s，改进版（GEMV + Autotune + Swizzle）可达 830~950 GB/s</figcaption>
</figure>

但仍有两个问题：**其一，上面的数据只讨论了 Decode，但 Prefill 时 W8A16 cuBLAS 路线整体均比 BF16 慢，「小 m 融合、大 m 反量化」的分流策略本身是否合理**; **其二，虽然 batch=64/128 的 decode 不再出现断崖式下降，但仍比 BF16 慢**。

## 3. 核心问题探究

### 3.1 反量化路径：分流真的有必要吗？

前面一直沿用「小 m 走融合 kernel 省带宽，大 m 走反量化 + cuBLAS 拼算力」的分流假设，但 Prefill 偏慢的问题始终没有解决。这个假设看似合理，却未被对照实验验证过。于是我们强制三条路径在 m = 1 ~ 16384 全区间对比，以单算子耗时作为依据。

<figure>
  <img src="{{ '/assets/images/full-model-quantization-and-operator-optimization/path_comparison.png' | relative_url }}" alt="BF16 / 融合 kernel / 临时反量化三路径随 m 的耗时对比" loading="lazy">
  <figcaption>图 3　gate_up_proj 三路径对照：临时反量化（红线）在 m = 1 ~ 8192 全区间都显著慢于融合 kernel，仅 m = 16384 打平</figcaption>
</figure>

**临时反量化路径在所有 m 上都不占优**，这条路径每一步都要付出「读 INT8 + 写 BF16 + cuBLAS 再读 BF16」约 3 倍权重流量的固定开销，而融合 kernel 与 cuBLAS 的计算效率差距在大 m 下较小，根本补不回来。

W8A16 全融合才是最优策略，分流阈值被提到极大值，反量化路径仅保留用于对照。端到端 prefill 对照也印证了这一点：

| prompt | batch | 走反量化(ms) | W8A16 全融合(ms) |
| --- | ---: | ---: | ---: |
| 512 | 8 | 579.8 | **436.0** |
| 2048 | 4 | 381.3 | **234.9** |
| 2048 | 8 | 590.1 | **460.8** |

### 3.2 Batch64/128 性能下降

用 Nsight Systems 抓取纯 Decode 阶段的 kernel 耗时后发现，**同一个融合 kernel，在模型中比在独立算子里慢得多**——模型中 `_w8a16_matmul_kernel` 每步合计 20.65ms，比 BF16 cuBLAS 的 18.28ms 还慢。根因最终定位在 autotune 的缓存键设计上。

```python
m_bucket = min(64, max(16, triton.next_power_of_2(m)))  # m≥64 全部截到 64
```

autotune 按 **(m_bucket, n, k)** 缓存最优配置。模型 warmup 首先执行 m=16384 的大 prefill，在 key **(64, n, k)** 下选出了适合大 m 的配置；而 Decode batch=64/128 也落在同一个 key 上，直接复用了为大 prefill 选出的配置，没有针对自己重新调优。而在独立算子测试中，我们是单独针对每个 batch 调优配置的。

修复分两步：

1. **m_bucket 不再截断到 64**，decode batch=64/128 各自独立调优；
2. **大 m（>512）改用固定配置绕过 autotune**。Prefill 不走 CUDA Graph，ShareGPT 中各请求的 Prefill 长度各异，取消截断后每个新 m 桶首次出现都要现场实测几十组候选配置，调优开销随负载反复发生。大 m 计算受限、配置不敏感，固定配置即可。

修复前后对比如下：

| batch | BF16 Decode (ms) | 修复前 Decode (ms) | 修复后 Decode (ms) | 加速比变化 | BF16 Prefill (ms) | 修复前 Prefill (ms) | 修复后 Prefill (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 21.67 | 23.84 | 12.66 | 0.91× → **1.71×** | 722.1 | 768.9 | 786.0 |
| 128 | 24.01 | 27.64 | 20.58 | 0.87× → **1.17×** | 1167.5 | 1556.6 | 1574.0 |

## 4. 终版离线 W8A16 评测

### 4.1 实现思路

终版方案在初版的离线量化基础上，计算路径统一为**全融合 Triton kernel**，按 m 分三档：

| 档位 | 实现 | 设计目的 |
| --- | --- | --- |
| m = 1 | 专用 GEMV kernel | 寄存器归约 + 向量化加载，打满带宽 |
| m = 2 ~ 512 | matmul kernel | tl.dot + L2 Swizzling，BLOCK_M/N/K 全量 autotune，m 桶不截断 |
| m > 512 | 固定配置 matmul | 绕过 autotune，避免变长 prefill 的调优风暴 |

### 4.2 实验结果

#### 显存

| 指标 | BF16 | 终版 W8A16 | 变化 |
| --- | ---: | ---: | ---: |
| GPU 静态权重显存 | 15,622.6 MiB | 8,411.0 MiB | **-46.2%** |
| KV Cache blocks（256 tokens/block） | 98 | 299 | **3.05×** |
| 最大 2048-token 并发序列数 | 12 | 37 | **3.08×** |

#### 固定 Batch

全档位 decode 均超过 BF16，随着 batch 的增大，权重量化带来的收益在降低，瓶颈从 Memory 逐渐转移至 Compute。

| batch | BF16 Decode (ms) | 终版 W8A16 Decode (ms) | 加速比 | BF16 Prefill (ms) | 终版 Prefill (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.74 | 9.12 | **1.84×** | 21.7 | 19.0 |
| 4 | 17.50 | 9.36 | **1.87×** | 46.3 | 48.1 |
| 8 | 17.60 | 9.41 | **1.87×** | 89.5 | 96.7 |
| 16 | 18.00 | 9.72 | **1.85×** | 177.9 | 192.1 |
| 32 | 18.99 | 10.25 | **1.85×** | 360.7 | 390.0 |
| 64 | 20.65 | 11.89 | **1.74×** | 714.6 | 794.4 |
| 128 | 22.88 | 19.39 | **1.18×** | 1102.1 | 1589.7 |

#### ShareGPT 真实负载


| 模式 | 总耗时 (s) | Output 吞吐 (tok/s) | Total 吞吐 (tok/s) | 相对 BF16 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 61.53 | 1,248.23 | 1,966.00 | 1.00× |
| 终版 W8A16 | **39.52** | **1,943.19** | **3,060.60** | **+55.7%** |

#### 单算子基准

gate_up 在 m≤64 时保持约 2× 加速; m=256 时两者持平——此时 BF16 已接近纯计算极限（实测 321.6us ≈ 理论值 312us，51.5 GFLOP(理论计算量) / 165 TFLOPS(理论算力峰值)），INT8 的带宽收益耗尽，符合预期。

| m | gate_up BF16 (us) | gate_up W8A16 (us) | 加速比 | down BF16 (us) | down W8A16 (us) | 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 207.56 | 106.02 | 1.96× | 107.91 | 27.83 | 3.88×* |
| 32 | 224.23 | 115.26 | 1.95× | 117.53 | 37.31 | 3.15×* |
| 64 | 243.94 | 121.16 | **2.01×** | 128.74 | 55.37 | **2.33×** |
| 128 | 263.95 | 182.07 | **1.45×** | 143.38 | 96.11 | **1.49×** |
| 256 | 321.58 | 324.12 | 0.99× | 168.12 | 172.32 | 0.98× |

#### GSM8K 精度评测


| 模式 | strict-match | flexible-extract |
| --- | ---: | ---: |
| BF16 | 91.2% | 91.6% |
| 终版 W8A16 | 92.4% | 92.4% |

三轮迭代的 decode 加速比全景如下：

<figure>
  <img src="{{ '/assets/images/full-model-quantization-and-operator-optimization/decode_speedup_iterations.png' | relative_url }}" alt="初版、第二版、终版 decode 加速比随 batch 变化" loading="lazy">
  <figcaption>图 4　三轮迭代 decode 加速比：初版小收益且 batch=128 悬崖，第二版小中 batch 提升但高 batch 回退，终版全档位超过 BF16</figcaption>
</figure>

## 总结

至此，实现了一个较为完善的 W8A16 量化并全面评估了其收益。

W8A16 的收益来源很单一：**权重读取量减半**。因此它是否有效，取决于权重读取在你的推理成本中占多大比重，以及显存是否是你的主要约束。

比较适合的场景：

- **显存受限的单卡部署**：权重减半直接转化为更大的 KV Cache 和更高的并发上限，这是量化最确定的收益。
- **Decode 为主的在线服务**：小中 batch 的 decode 是带宽受限场景，权重读取占主导，本实验这类负载能获得 1.2~1.9× 的加速；长文本生成、多轮对话等 decode 占比高的负载收益更明显。

收益有限的场景：

- **大 Prefill 为主的负载**：长文档理解、大批量离线推理等计算受限的场景下，量化省下的带宽没有意义。
- **大 batch 高吞吐场景**：batch 越大越接近计算极限，量化红利同样被稀释。

简单来说，当并发不足、算力闲置时，量化通过扩大并发提高吞吐；当算力已经饱和时，并发再多也换不来吞吐，量化只剩下"可能略慢"的代价。还有一点在于，虽然本实验中量化对 GSM8K 精度似乎没什么影响，但在更难的任务上是有可能掉点的，需要按具体任务评测后再决定量化是否值得。

