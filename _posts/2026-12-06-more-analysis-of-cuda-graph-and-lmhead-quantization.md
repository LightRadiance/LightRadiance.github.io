---
layout: post
title: "More Analysis of CUDA Graph and LMHead Quantization"
date: 2026-12-06
description: "对 CUDA Graph 与 LMHead 量化的性能表现进行更全面的分析"
tags: [AI Infra]
---

在 [**A Small Attempt of Performance Analysis Tools**]({% post_url 2026-11-25-a-small-attempt-of-perfomance-analysis-tools %}) 文章结尾，我们尝试使用性能工具定位瓶颈，并进行改进与评估，但实验条件过于局限，因此这里扩大条件进一步测试。

实验整体设置如下表所示。

| 项目 | 内容 |
| --- | --- |
| 推理框架| Nano vLLM |
| 性能分析工具 | Night System/Compute |
| 模型 | Qwen3-0.6B |
| 显卡 | 单张 RTX3060(6144MiB)|

## 1. CUDA Graph

### 1.1 实验设置

| 项目 | 内容 |
| --- | --- |
| decode路径 | Eager/CUDA Graph |
| batch size | 1/3/4/8/16/32/48/64/mixed |
| 输入 token 数 | 128(short)/1024(long)/mixed |
| 最大输出 token 数 | 16 |
| Warm Up | 2 轮 |
| Repeat | 5 次 |

```bash
for workload in b1-short b1-long b3-short b4-short b4-long b8-short b8-long b16-short b32-short b64-short mixed; do
  python -m "$study.bench_decode" --workload "$workload" > "$run/$workload-eager.json"
  python -m "$study.bench_decode" --workload "$workload" --graph > "$run/$workload-graph.json"
done
```

### 1.2 实验结果

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/cuda_graph_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 1　CUDA Graph 性能对照表</figcaption>
</figure>

### 1.3 分析

图中 short 和 long 分别表示输入 token 数为 128/1024; mixed 输入包括 batch 为 128/512 以及输入 token 数为 12/16/24/32 的变长混合请求。

#### Batch 视角

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/batch_short_table.png' | relative_url }}" loading="lazy">
  <figcaption>图 2　不同 Batch 下（short）CUDA Graph 性能对照表</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/batch_short_decode_p50.png' | relative_url }}" loading="lazy">
  <figcaption>图 3　不同 Batch 下（short）Decode P50 耗时曲线</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/batch_short_speedup.png' | relative_url }}" loading="lazy">
  <figcaption>图 4　不同 Batch 下（short）Decode 加速比曲线</figcaption>
</figure>

框架中预录制的 Batch 数值包括 1、2、4、8、16、32、48、64等，实验中还选取了一些预录制中不包含的数值。

**当输入类型为 short 时，随着 Batch 增大，可以看到 Decode 加速比在逐渐降低。**原因在于小 Batch 下每个 Kernel 的执行时间很短，无法掩盖 CPU 发射时间，导致相邻 Kernel 之间存在大量等待区间。随着 Batch 增大，每个 Kernel 的执行时间变长，等待区间会逐渐减少，CPU Kernel 发射带来的瓶颈逐渐减小，因此 CUDA Graph 带来的收益也随之减小。我们可以使用 `Nsight System` 验证这一想法，选择 Batch1 与 Batch 64 作对照。

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/batch1_cudagraph.png' | relative_url }}" loading="lazy">
  <figcaption>图 5 Batch1 Nsight System(no CUDA Graph)</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/batch64_cudagraph.png' | relative_url }}" loading="lazy">
  <figcaption>图 6 Batch64 Nsight System(no CUDA Graph)</figcaption>
</figure>

#### 输入 Token 视角

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/input_len_table.png' | relative_url }}" loading="lazy">
  <figcaption>图 7　不同输入长度（short/long）下 CUDA Graph 性能对照表</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/input_len_decode_p50.png' | relative_url }}" loading="lazy">
  <figcaption>图 8　不同输入长度下 Decode P50 耗时曲线</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/input_len_speedup.png' | relative_url }}" loading="lazy">
  <figcaption>图 9　不同输入长度下 Decode 加速比曲线</figcaption>
</figure>

**同一 Batch 下，当输入类型从 short 变为 long 时，Decode 加速比都会下降。**这是由于 long 类型输入下，涉及更多的历史 KV 读取与处理，而在小 Batch 的 Eager 模式下， 因为多余的工作可以填充进 Kernel 之间的等待区间，对 Decode 耗时影响更小，但对于 CUDA Graph 模式则是实实在在的耗时增加。


<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/input_len_speedup_ratio.png' | relative_url }}" loading="lazy">
  <figcaption>图 10　不同 Batch 下 long 与 short 加速比比值曲线</figcaption>
</figure>

**在该实验设置下，随着 Batch 增大，切换输入类型(short->long)对 CUDA Graph 带来的加速比削弱逐渐加重。**由于随着 Batch 继续增大，CUDA Graph 带来的加速比趋近于 1，因此可以猜测这种削弱应该是先加重后减轻的。

#### Mixed 混合视角

| 请求 | 输入 token | 输出 token | 入队时机 |
| --- | ---: | ---: | --- |
| 1 | 128 | 12 | 开始时 |
| 2 | 512 | 24 | 开始时 |
| 3 | 256 | 32 | 开始时 |
| 4 | 128 | 16 | 第 4 个 Decode step 结束后 |
| 5 | 256 | 24 | 第 4 个 Decode step 结束后 |

这里模拟一个更真实的负载输入，输入长度不同且请求动态变化，可以看到仍有不错的加速比。

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/mixed_table.png' | relative_url }}" loading="lazy">
  <figcaption>图 11　Mixed 负载下 CUDA Graph 性能对照表</figcaption>
</figure>

### 1.4 补测

**在这个测试结果中，最令人感到疑惑的是 Prefill 的耗时为什么会因为 CUDA Graph 的启用而发生明显变化。**经过探究发现，这与硬件状态有关，GPU 的温度与频率会明显影响实验结果，而我们本次实验中预热阶段不够充分，导致 GPU 没有达到一个稳定的温度区间。

增大预热轮数与重复实验次数后，补测了一组实验，如下表所示，这个结果中的 Prefill 耗时变化符合我们的直觉，同时其他数据也有明显改变，但并不影响前面得出的结论。实验时一定尽可能保证硬件状态一致，否则可能无法得出有效的结论。

| 监控指标 | 采样范围 | 每轮中位数 |
| --- | ---: | ---: |
| GPU 温度 | 79–83°C | 81–82°C |
| SM 时钟 | 1.59–1.95 GHz | 1.68–1.76 GHz |
| 显存时钟 | 7001 MHz | — |

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/cuda_graph_warm_paired_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 12 CUDA Graph 性能对照表(充分预热)</figcaption>
</figure>


## 2. LMHead Quantization

### 2.1 实验设置

这里补充了三组实验:

1.LMHead 单算子量化性能对照

| 项目 | 内容 |
| --- | --- |
| 精度 | BF16/W8A16 |
| decode路径 | Eager/CUDA Graph |
| batch size | 1/4/8/16/32/64 |
| Warm Up | 20 轮 |
| Iteration | 50 次 |
| Repeats | 5 次 |
| 显卡 | 单张 RTX3060(6144MiB) / 单张 RTX4090(6144MiB)|
| GPU 温度 | 3060:72~74℃ / 4090:52~63℃ |

2.LMHead 整模型推理量化性能对照

| 项目 | 内容 |
| --- | --- |
| 精度 | BF16/W8A16 |
| decode路径 | Eager/CUDA Graph |
| batch size | 1/4/8/16/32 |
| GPU 温度 | 81~83℃ |

3.LMHead 量化质量分析

在 [**A Small Attempt of Performance Analysis Tools**]({% post_url 2026-11-25-a-small-attempt-of-perfomance-analysis-tools %}) 中只比较了量化后单步生成质量，这里衡量整段生成差异。这里包括两个质量评估实验: 给定自定义数据集(开放式问题与确定性问题)，评估 BF16 与 W8A16 的输出差异; 给定 GSM8K 公开数据集，在测试集前 250 题上，从格式与答案角度分别评估准确率差异。

| 项目 | 内容 |
| --- | --- |
| 精度 | BF16/W8A16 |
| seed | 0/1 |
| temperature | 0.6 |
| 最大输出 token 数 | 192 |

```bash
for seed in 0 1; do
  for backend in bf16 w8a16; do
    python -m "$study.eval_generation" --lm-head-backend "$backend" --seed "$seed" \
      > "$lm_head_run/generation-$backend-$seed.json"
  done
  python -m "$study.eval_generation" --compare \
    "$lm_head_run/generation-bf16-$seed.json" "$lm_head_run/generation-w8a16-$seed.json" \
    > "$lm_head_run/quality-$seed.json"
done
```

| 项目 | 内容 |
| --- | --- |
| 精度 | bf16/w8a16 |
| seed | 0 |
| temperature | 0(去掉随机采样) |
| 最大输出 token 数 | 256 |

```bash
data_url=https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data
curl -fsSL --retry 2 "$data_url/train.jsonl" -o "$gsm8k_data/train.jsonl"
curl -fsSL --retry 2 "$data_url/test.jsonl" -o "$gsm8k_data/test.jsonl"
for backend in bf16 w8a16; do
  python -m "$study.eval_gsm8k" --data-dir "$gsm8k_data" --lm-head-backend "$backend" \
    --num-fewshot 5 --fewshot-seed 0 --limit 250 --output "$gsm8k_run/gsm8k-$backend.json"
done
```


由于在 [**A Small Attempt of Performance Analysis Tools**]({% post_url 2026-11-25-a-small-attempt-of-perfomance-analysis-tools %}) 中实现的 LMHead 量化 Kernel 是专门针对 GEMV 设计的，只支持 batch=1 的输入，因此这里重新设计了 Kernel，量化方式仍为 W8A16。Kernel 设计思路是对输入维与输出维切分，并沿隐藏维遍历。这里对切分大小做了一些约束，参考 [**Trion 文档**](https://triton-lang.org/main/python-api/triton.language.html)以及 [**Nvidia PTX 指令说明**](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

```python
@triton.jit
def lm_head_w8a16_kernel(
    X, W, S, Y, BATCH,
    VOCAB: tl.constexpr, HIDDEN: tl.constexpr,
    BLOCK_BATCH: tl.constexpr, BLOCK_VOCAB: tl.constexpr, BLOCK_HIDDEN: tl.constexpr,
):
    batch = tl.program_id(1) * BLOCK_BATCH + tl.arange(0, BLOCK_BATCH)
    token = tl.program_id(0) * BLOCK_VOCAB + tl.arange(0, BLOCK_VOCAB)
    accumulator = tl.full((BLOCK_BATCH, BLOCK_VOCAB), 0, tl.float32)
    for block in range(tl.cdiv(HIDDEN, BLOCK_HIDDEN)):
        k = block * BLOCK_HIDDEN + tl.arange(0, BLOCK_HIDDEN)
        x = tl.load(
            X + batch[:, None] * HIDDEN + k[None, :],
            (batch[:, None] < BATCH) & (k[None, :] < HIDDEN),
            other=0,
        )
        weight = tl.load(
            W + token[:, None] * HIDDEN + k[None, :],
            (token[:, None] < VOCAB) & (k[None, :] < HIDDEN),
            other=0,
        )
        accumulator = tl.dot(x, tl.trans(weight.to(tl.bfloat16)), accumulator)
    scale = tl.load(S + token, token < VOCAB, other=0)
    tl.store(
        Y + batch[:, None] * VOCAB + token[None, :],
        accumulator * scale[None, :],
        (batch[:, None] < BATCH) & (token[None, :] < VOCAB),
    )

## 示例输入
block_batch = min(64, max(16, triton.next_power_of_2(batch)))
block_vocab, block_hidden = max(16, block_rows), 64
grid = (triton.cdiv(vocab, block_vocab), triton.cdiv(batch, block_batch))
lm_head_w8a16_kernel[grid](
    x.contiguous(), packed, scales, logits, batch, vocab, hidden,
    block_batch, block_vocab, block_hidden, num_warps=num_warps,
)
```

### 2.2 实验结果及分析

#### LMHead 单算子量化分析  

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/projection_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 13 LMHead 量化性能随 Batch 变化</figcaption>
</figure>

**LMHead 量化在除 Batch 64 以外的实验组上都表现出明显的加速**。如果 DRAM 的带宽利用率不变，LMHead W8A16 量化理论上能带来 2x 的加速比，这里的加速比数值也很接近，证明 LMHead 瓶颈的确在 DARM 访问。

然而奇怪的是，为什么 Batch 64 下加速比大幅降低呢？先使用 `ncu` 看一下这几组 LMHead 运行时的具体信息。

| 指标 | B=32 BF16 | B=32 W8A16 | B=64 BF16 | B=64 W8A16 |
| --- | ---: | ---: | ---: | ---: |
| Grid (CTA (Cooperative Thread Array)数) | 1,187  | 2,374  | 1,187  | 2,374  |
| DRAM 读数据量 | 312.6 MB | 156.4 MB | 314.7 MB | 158.2 MB |
| DRAM 带宽利用率 | 81.2%<br>(272.5 GB/s) | 85.1%<br>(285.6 GB/s) | 83.4%<br>(280.0 GB/s) | 46.8%<br>(157.2 GB/s) |
| L2 读流量 | 389 MB<br>(12.15M sec) | 312 MB<br>(9.74M sec) | 467 MB<br>(14.59M sec) | 779 MB<br>(24.33M sec) |
| L2 带宽利用率 | 36.5% | 60.2% | 44.2% | 76.5%<br> |
| Tensor Core 利用率 | 43.1% | 43.8% | 42.7% | 45.0% |
| 实测耗时 | 1.18 ms | 0.58 ms（2.02×） | 1.20 ms | 1.11 ms（1.08×） |

猜测1: L2 访问瓶颈  

从指标上来看，Batch 64 下使用 W8A16 量化后， DRAM 读数据量确实减少约一半，但 L2 读流量大幅增加，我们可以计算 L2 读流量的理论值(L1/SM 向 L2 发起请求数)。

| 场景 | 权重 | CTA×X | 理论值 |  实测值 |
| --- | :---: | :---: | :---: | :---: |
| B=32 BF16 (1,187 CTA) | 311.2 MB | 77.8 MB |  389.0 MB | 389 MB |
| B=32 W8A16 (2,374 CTA) | 155.6 MB | 155.6 MB |  311.2 MB | 312 MB |
| B=64 BF16 (1,187 CTA) | 311.2 MB | 155.6 MB |  466.7 MB | 467 MB |
| B=64 W8A16 (2,374 CTA) | 155.6 MB | 311.2 MB |  466.8 MB | 779 MB |

可以发现实测值比理论值多出了将近一倍的访问量，意味着可能存在非合并访存，由于具体的线程访问布局是由 Triton 决定的，无法从代码直接定位问题，但可以通过 Nsight Compute 提供的 Source 页面确认，查看 L2 Theoretical Sectors Global Excessive 指标。

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/nsight_compute_source.png' | relative_url }}" loading="lazy">
  <figcaption>图 14 Nsight Compute Source</figcaption>
</figure>

```bash
LDGSTS.E.BYPASS.128 P6, [R19][R10.64+0x100]
LDGSTS.E.BYPASS.128 P6, [R41][R10.64+0x110]
LDGSTS.E.BYPASS.128 P4, [R3][R16.64+0x100]
LDGSTS.E.BYPASS.128 P4, [R9][R16.64+0x110]
```

Source 里的 SASS 机器码是从一条线程的视角来看的，并可以追溯回源码，重点关注 LDGSTS 这几行代码。"128" 表示搬运 128 个 bit，相当于 16 个字节。同时发现两条指令之间恰好相差 16 个字节，这意味着不得不分两次访问连续的 32 字节，而硬件最小传输单元为一个 Sector(32字节)，这种访问方式将导致同一个 Sector 被请求两次，多条线程之间的访存无法合并。

那么问题真的完全在于 L2 访问瓶颈吗？最简单的验证方式是减少对于权重的拆分，从而降低 X 的请求量，使 L2 访问压力降低。这里将权重的划分块数直接减少为原来的一半，那么 L2 请求数也将减少一半，实测耗时仅仅从 1200us 降低到 1053us，因此加速比降低原因并不完全在此。

猜测2: 算力瓶颈

小 Batch 时由于加载权重所需时间较长，计算被掩盖在访存流水线中。但随着 Batch 不断增大，计算量不断增长，访存流水线无法在掩盖计算，所以有没有可能是遇到了算力瓶颈？最简单的验证方式是降低计算量，这里直接把累加精度从 FP32 改为 FP16，实测耗时只降低了几十微妙，并非算力瓶颈问题。

猜测3: 双短板效应

问题并非访存或计算量单独造成，而是两者共同作用的结果，就像木桶的两块短板，因此同时采用猜测1和猜测2中使用的方法，最终可以把加速比提升到 1.6x 左右。

#### LMHead 单算子量化分析(RTX4090 扩展测试)

在 RTX4090 上进行测试，看同样的 Kernel 能否在不同 GPU 上保持性能一致。

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/projection_summary2.png' | relative_url }}" loading="lazy">
  <figcaption>图 15 LMHead 量化性能随 Batch 变化(RTX4090)</figcaption>
</figure>

整体加速比大致在 1.2x 左右，劣于 RTX3060，这其实也符合预期，主要是因为对比的基线走的是 NVIDIA cuBLAS 优化，它针对不同的 GPU 有针对性优化。而我们设计的固定 Kernel 往往很难在不同 GPU 上(架构、算力、带宽不一致)获得相同的性能收益，我们需要根据不同 GPU 的硬件参数进行特调，以期获得最佳效果。RTX4090 Tensor Core 算力为 330 TFLOPS FP16，而 RTX3060 只有 25 TFLOPS FP16，同时前者的带宽是后者的三倍左右，小的 BK 无法拉起高带宽，这里将 BK 翻倍，并将流水线预取级数提高为 3。

| Batch | BF16 cuBLAS (µs)  | 调优后有效 DRAM 带宽 | 加速比变化 |
| ---: | ---: | :---: | :---: |
| 1 | 329.27 | 904 GB/s (89.7%) | 1.22× → 1.91× |
| 4 | 336.40 | 890 GB/s (88.3%) | 1.21× → 1.92× |
| 8 | 340.47  | 878 GB/s (87.1%) | 1.21× → 1.92× |
| 16 | 344.81 | 860 GB/s (85.3%) | 1.19× → 1.91× |
| 32 | 355.84 | 820 GB/s (81.3%) | 1.28× → 1.88× |
| 64 | 368.37 | 722 GB/s (71.6%) | 1.27× → 1.71× |

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/projection_tuned_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 16 LMHead 量化性能随 Batch 变化(RTX4090, 调优)</figcaption>
</figure>

#### LMHead 整模型推理量化性能对照

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/lm_head_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 17 LMHead 整模型推理量化性能随 Batch 变化</figcaption>
</figure>

Eager 模式下主要瓶颈在于 CPU 端 Kernel 发射，LMHead 量化带来的性能微乎其微，加速比基本在 1.01x 附近; CUDA Graph 模式下，量化带来的收益才稍稍显现，加速比保持在 1.1x 附近。

#### LMHead 量化质量分析

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/quality_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 18 LMHead 量化质量分析</figcaption>
</figure>

量化对长回答还是有相当概率产生影响的，并且这种影响将从分叉处开始不断放大，下面展示了一个分叉的例子。这种任务一般没有标准答案，不太好评估回答质量，整体句式结构差不多。

**故事一：**\n\n那封信没有署名，信封上只有一行模糊的字迹写着“亲爱的艾米莉。”信纸边缘微微卷起，像是被风吹过的风信子。信中夹着一张照片，照片里是艾米莉在花园里种花的场景，她穿着一件淡蓝色的花衬衫，阳光透过树叶洒在她的脸上，像一束温柔的光。\n\n信纸上的字迹被风吹得有些模糊，但艾米莉知道，这封信不是从她自己寄来的，而是从她母亲那里寄来的。母亲总说信是来安慰她，别人都不知道她那封信的来处。\n\n

**故事一：**\n\n那封信没有署名，信封上只有一行模糊的字迹写着“亲爱的艾米莉。”信纸边缘微微卷起，像是被风吹过的风信子。信中夹着一张照片，照片里有一个穿着白裙子的女孩，她的眼睛清澈而明亮，仿佛在诉说着一个秘密。\n\n艾米莉坐在窗前，望着信纸，轻轻合上它。她知道这封信没有署名，但信中却藏着她最珍贵的回忆。她开始思考，到底是谁写下这封信的？信纸上的字迹，是否真的只是她自己的笔迹？她仿佛在寻找答案，而她，不知道。\n\n

<figure>
  <img src="{{ '/assets/images/more-analysis-of-cuda-graph-and-lmhead-quantization/gsm8k_summary.png' | relative_url }}" loading="lazy">
  <figcaption>图 19 GSM8K数据集测试结果</figcaption>
</figure>

在 GSM8K 公开数据集上测试，可以看出量化会略微降低模型回答的准确率，但基本可以算作扰动误差。

## 总结

本文在 [**A Small Attempt of Performance Analysis Tools**]({% post_url 2026-11-25-a-small-attempt-of-perfomance-analysis-tools %}) 的基础上进一步对 CUDA Graph 和 LMHead 量化性能进行了分析，但仍存在局限性: 模型使用 Qwen3-0.6B，比较 Toy，后续应该在更大的模型上进行分析; 量化局限于 LMHead，且实现比较粗糙，后续可以尝试整体量化，而非局部，局部量化带来的收益实在有限。
