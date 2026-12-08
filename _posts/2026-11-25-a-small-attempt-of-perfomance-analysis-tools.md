---
layout: post
title: A Small Attempt of Performance Analysis Tools
date: 2026-11-25
description: 借助 Night System/Compute, Torch Profiler 定位推理框架性能问题
tags: [AI Infra]
---

学习一些常用的性能分析工具可以帮助我们快速定位推理瓶颈，这里借助 Nano vLLM 框架进行一次简单的推理性能分析，找到可能存在的瓶颈并尝试改进。通过发现瓶颈、分析原因、优化以及验证的闭环逻辑，初步掌握 Night System, Night Compute 与 Torch Profiler 等性能分析工具的使用。

## 0. 实验设置

| 项目 | 内容 |
| --- | --- |
| 推理框架| Nano vLLM |
| 性能分析工具 | Night System/Compute, Torch Profiler|
| 请求数/batch size | 1 |
| 输入 token 数 | 128 |
| 输出 token 数 | 16 |
| 模型 | Qwen3-0.6B |
| 显卡 | 单张 NVIDIA RTX3060(6144MiB)|

**注: This is just a small attempt!**

## 1. 性能分析工具

简单跑一组测试，先上手常见的性能分析工具，测试函数如下，对 prefill 与 decode 分别做 mark 标记，在我们的实验配置下，一次测试会有 1 次 prefill 与 15 次 decode。

```python
def run_steps(llm, mark):
    start = perf_counter()
    with mark("prefill"):
        completed, _ = llm.step()
    prefill_end = perf_counter()

    decode_steps = 0
    while not llm.is_finished():
        with mark("decode"):
            outputs, _ = llm.step()
        completed.extend(outputs)
        decode_steps += 1

    torch.cuda.synchronize()
    end = perf_counter()
    output_tokens = sum(len(token_ids) for _, token_ids in completed)
    return prefill_end - start, end - prefill_end, decode_steps, output_tokens

```

#### Nsight Systems

Nsight Systems 属于系统级性能分析器，从全局角度诊断性能问题，它可以提供 CUDA API 调用、CUDA Hardware(Kernel/Memory) 的活动时间线，主要与 CPU 和 GPU 的调度活动相关。代码中使用 `torch.cuda.profiler` 启动分析。

```python
from torch.cuda import profiler as cuda_profiler
with cuda_profiler.profile():
    run_steps(llm, torch.cuda.nvtx.range)
```

然后在命令行中使用 `nsys profile` 启动程序生成分析结果，这里的参数主要是限制抓取的内容和时间，保证结果简洁性，最终会输出
`eager.nsys-rep` 文件。

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -o "./eager" \
  python -m scripts.profile_inference --mode cuda
```
生成以后可以直接通过 `nsys stats` 查看日志关键信息，这里指定生成的表格分别与 CUDA Kernel 与 CUDA API 调用相关。

```bash
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum "./eager.nsys-rep"
```

| Time (%) | Total Time (ns) | Instances | Avg (ns) | Med (ns) | Min (ns) | Max (ns) | StdDev (ns) | Name |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 51.1 | 45,834,741 | 856 | 53,545.3 | 41,663.0 | 28,864 | 1,006,030 | 126,278.0 | `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, (int)128, (int…` |
| 21.3 | 19,143,080 | 840 | 22,789.4 | 23,903.5 | 18,080 | 30,303 | 3,921.4 | `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(T1::Par…` |
| 5.3 | 4,719,020 | 56 | 84,268.2 | 84,366.5 | 71,935 | 96,798 | 12,065.5 | `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` |
| 4.9 | 4,389,981 | 420 | 10,452.3 | 10,400.0 | 9,856 | 14,720 | 391.0 | `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<(int)128, (int)64, (int)128, (int)4, (…` |
| 4.0 | 3,608,612 | 1,752 | 2,059.7 | 2,015.5 | 1,536 | 7,904 | 324.4 | `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0` |

| Time (%) | Total Time (ns) | Num Calls | Avg (ns) | Med (ns) | Min (ns) | Max (ns) | StdDev (ns) | Name |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 40.1 | 15,240,310 | 112 | 136,074.2 | 2,252.5 | 1,580 | 1,681,331 | 335,511.8 | `cudaMemcpyAsync` |
| 31.3 | 11,890,275 | 4,088 | 2,908.6 | 2,639.0 | 1,797 | 34,370 | 1,698.6 | `cuLaunchKernel` |
| 21.9 | 8,313,458 | 2,767 | 3,004.5 | 2,802.0 | 2,062 | 37,671 | 1,138.3 | `cudaLaunchKernel` |
| 3.4 | 1,289,733 | 448 | 2,878.9 | 2,746.5 | 2,259 | 11,034 | 718.8 | `cuLaunchKernelEx` |
| 2.3 | 860,478 | 840 | 1,024.4 | 456.0 | 343 | 465,452 | 16,043.5 | `cuKernelGetFunction` |

由于篇幅原因，这里只展示每个表格的前五项。以 GPU Kernel 表格为例，所有项按消耗时间由高到底排序，我们快速查找每个 GPU Kernel 总调用次数(Instances)，消耗时间的平均数(Avg)、中位数(Med)、最小数(Min)、最大数(Max)、标准差(StdDev)，Kernel 名称，根据这些数据来分析优化方向。

`nsys-ui` 则提供更直观的方式查看日志，启动后直接打开对应日志文件，可以看到沿时间轴分布的活动。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/nsight-system+cuda.png' | relative_url }}" loading="lazy">
  <figcaption>图 1：Nsight System 可视化</figcaption>
</figure>

CUDA HW 记录 GPU 的 Kernel/Memory 活动，Threads 记录 CPU 端的 python 线程活动。

| 轨道 | 记录信息 |
| --- | --- |
| Kernel | 正在执行的核函数 |
| Memory | 正在发生的内存拷贝活动(HToD/DToH/DToD) |
| NVTX | mark 标记事项 |
| CUDA API | CPU 发起一个 CUDA API 请求所消耗的时间 |

#### Torch Profiler

Torch Profiler 从 Pytorch 框架内部进行算子级分析，既提供 CPU 端启动 Kernel 信息，也提供 GPU 端执行 Kernel 信息，比 Nsight Systems 提供的信息更丰富具体。我们可以定位到一个具体的 python 函数，并且能看到这个函数的基本信息(如函数名，输入、输出形状，Kernel 定义等)，便于直接从代码层面定位问题。代码中使用 `torch.profiler` 启动分析。

```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    run_steps(llm, record_function)
events = prof.key_averages()
print(events.table(sort_by="self_cpu_time_total", row_limit=10))
print(events.table(sort_by="self_device_time_total", row_limit=10))
args.trace.parent.mkdir(parents=True, exist_ok=True)
prof.export_chrome_trace(str(args.trace))
print(f"Trace saved to {args.trace}")
```

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | Self CUDA | Self CUDA % | CUDA total | CUDA time avg | # of Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode` | 26.47% | 89.568ms | 91.55% | 309.803ms | 20.654ms | 0.000us | 0.00% | 72.178ms | 4.812ms | 15 |
| `Torch-Compiled Region: 2/2` | 8.57% | 28.999ms | 12.73% | 43.076ms | 51.281us | 0.000us | 0.00% | 1.540ms | 1.833us | 840 |
| `Torch-Compiled Region: 0/5` | 7.30% | 24.687ms | 11.15% | 37.724ms | 44.910us | 0.000us | 0.00% | 1.335ms | 1.589us | 840 |
| `aten::mm` | 6.46% | 21.851ms | 9.25% | 31.311ms | 17.318us | 71.106ms | 84.28% | 71.124ms | 39.339us | 1808 |
| `TorchDynamo Cache Lookup` | 5.97% | 20.216ms | 5.97% | 20.216ms | 7.432us | 0.000us | 0.00% | 0.000us | 0.000us | 2720 |
| `Torch-Compiled Region: 1/2` | 4.80% | 16.245ms | 8.09% | 27.363ms | 65.150us | 0.000us | 0.00% | 1.140ms | 2.714us | 420 |
| `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0` | 4.71% | 15.924ms | 6.36% | 21.506ms | 12.275us | 3.066ms | 3.63% | 3.066ms | 1.750us | 1752 |
| `cudaMemcpyAsync` | 4.11% | 13.919ms | 4.11% | 13.919ms | 124.273us | 0.000us | 0.00% | 0.000us | 0.000us | 112 |
| `cuLaunchKernel` | 3.69% | 12.489ms | 3.69% | 12.489ms | 3.055us | 0.000us | 0.00% | 0.000us | 0.000us | 4088 |
| `Torch-Compiled Region: 3/2` | 3.63% | 12.283ms | 5.20% | 17.586ms | 41.871us | 0.000us | 0.00% | 671.089us | 1.598us | 420 |

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | Self CUDA | Self CUDA % | CUDA total | CUDA time avg | # of Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 307.514ms | 364.50% | 307.514ms | 20.501ms | 15 |
| `aten::mm` | 6.46% | 21.851ms | 9.25% | 31.311ms | 17.318us | 71.106ms | 84.28% | 71.124ms | 39.339us | 1808 |
| `void gemv2T_kernel_val<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, (int)128, (int…` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 45.571ms | 54.02% | 45.571ms | 53.237us | 856 |
| `prefill` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 26.106ms | 30.94% | 26.106ms | 26.106ms | 1 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(T1::Par…` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 18.067ms | 21.41% | 18.067ms | 21.508us | 840 |
| `lm_head` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 15.847ms | 18.78% | 15.847ms | 990.429us | 16 |
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 3.882ms | 4.60% | 3.882ms | 69.316us | 56 |
| `void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<(int)128, (int)64, (int)128, (int)4, (…` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 3.759ms | 4.46% | 3.759ms | 8.949us | 420 |
| `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0` | 4.71% | 15.924ms | 6.36% | 21.506ms | 12.275us | 3.066ms | 3.63% | 3.066ms | 1.750us | 1752 |
| `triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 3.066ms | 3.63% | 3.066ms | 1.750us | 1752 |

这里终端输出按 CPU/GPU 耗时排序的 Pytorch 算子、NVTX 事件、CUDA Kernel等 events，可以使用 Perfetto 可视化 json 日志。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/torch+perfetto.png' | relative_url }}" loading="lazy">
  <figcaption>图 2：Perfetto 可视化</figcaption>
</figure>

Pytorch 视角下沿时间轴的活动可视化更直观，可以看到 CPU 函数调用栈、GPU Kernel 函数调用 及每个 Kernel 是由 CPU 上哪个函数发起的。

图中 thread 667035 为 CPU 侧活动，轨道记录函数调用情况; stream 7 为 GPU 侧活动，轨道记录 Kernel 执行情况。

#### Nsight Compute

Nsight Compute 深入分析一个 GPU Kernel 的运行情况，它可以统计 Kernel 的运行时间、寄存器使用、算力利用率、带宽利用率等等，帮助定位其瓶颈所在。

```bash
ncu --profile-from-start off --nvtx --nvtx-include 'decode/' \
  --kernel-name 'regex:store_kvcache_kernel' --launch-count 1 \
  --section LaunchStats --section SpeedOfLight \
  -o "./kv-decode" python -m scripts.profile_inference --mode cuda
```

这里以 decode 状态下第一次运行 store_kvcache_kernel 为例，会生成一个 `kv-decode.ncu-rep` 文件，再次使用 `ncu --import` 命令格式化输出内容，我们可以轻而易举的看到 Kernel 的具体配置及性能分析。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/nsight-compute-kvcache-store.png' | relative_url }}"  loading="lazy">
  <figcaption>图 3：Nsight Compute 分析 store_kv_cache_kernel</figcaption>
</figure>

由于 batch 只有 1，数据量很小，因此 store_kvcache_kernel 算力利用率及带宽利用率都很低，但只要增大 batch，就可以看出 store_kvcache_kernel 的瓶颈在于 Memory 访问(DRAM Throughput)，这符合直觉。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/nsight-compute-kvcache-big-batch.png' | relative_url }}"  loading="lazy">
  <figcaption>图 4：更大的 batch 下的 store_kvcache_kernel</figcaption>
</figure>

## 2. 优化改进

我们通过分析上面的结果，来定位当前推理可能存在的瓶颈，并尝试进行优化。

### 2.1 CPU 瓶颈与 CUDA Graph

#### 瓶颈分析

观察图 1 最上方的 CUDA HW Kernel 活动图，相邻 Kernel 之间存在明显间隙，这意味着 CUDA 有相当一段时间在等待 CPU 的指令，而不是计算。这在数据量小、Kernel 切分细碎时比较常见，GPU 计算速度很快，而 CPU 指令开销较大，算子的发射速度慢于 GPU 处理速度。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/CPU算子发射瓶颈.png' | relative_url }}"  loading="lazy">
  <figcaption>图 5：CPU 算子发射瓶颈</figcaption>
</figure>

#### 解决方法

问题在于一次 Kernel Launch 开销太大，而带来的计算收益太小。CUDA Graph 提供了一种解决思路，它将多个 Kernel 打包为一个预录制的图，CPU 端只需发起一次指令即能执行图里的所有 Kernel。

#### 验证

Nano vLLM 在不开启 `enforce_eager` 时存在 Graph 优化，我们使用 Nsight Systems 来验证一下优化后的性能。

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-graph-trace=node -o "./eager_graph" \
  python -m scripts.profile_inference --mode cuda --graph
```

同样使用 `nsys-ui` 可视化结果日志，CUDA HW Kernel 活动变得十分连续，大部分时间 GPU 都在进行持续计算，只有 Decode 开始的准备时间处在空闲。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/CUDAGraph优化.png' | relative_url }}"  loading="lazy">
  <figcaption>图 6：CUDA Graph 优化</figcaption>
</figure>

我们可以通过统计 Prefill 与 Decode 的运行时间来定量分析优化的收益，可以看到，Decode 阶段推理速度有 2.6x 提升，收益显著。

| 指标 | 未开启 Graph 优化 | 开启 Graph 优化 |
| --- | ---: | ---: |
| Prefill | 16.48 ms | 16.62 ms |
| Decode | 13.25 ms/step（15 steps） | **5.65 ms/step**（15 steps） |
| Output | 16 tokens，74.33 tok/s | 16 tokens，**157.91 tok/s** |

### 2.2 Memory 吞吐瓶颈与量化

#### 瓶颈分析

图 1 中还有一个明显的异常，在每次 Decode 的末尾出现了一段较长的红色区间，它对应的是 `cudaMemcpyAsync` 操作。在 Decode 末尾确实需要把结果从 GPU 搬运到 CPU，但是为什么会有这么长时间的阻塞？观察上方的 CUDA HW 轨道可以发现，Decode 末尾处 CPU 端的指令已经发送完毕，而 GPU 忙于 Kernel 的运算，说明存在极耗时的 Kernel，需要结合 Torch Profiler 结果进一步定位。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/耗时Kernel.png' | relative_url }}"  loading="lazy">
  <figcaption>图 7：Decode 末尾 Kernel</figcaption>
</figure>

这是一个矩阵向量乘法运算，我们可以找到 CPU 端对应的启动代码，并看到输入张量的形状，据此判断耗时操作是 LMHead 处的矩阵乘法。它负责将隐藏特征映射到词表的 logits 分数，权重的形状为 (hidden num, vocab num)，由于词表 size 一般很大，因此这个权重也相当大。

我们需要借助 Nsight Compute 具体分析 Kernel 的瓶颈在哪，因此为 LMHead 打上 nvtx 标记，再使用 `ncu` 来具体分析日志。

```python
mark = record_function if args.mode == "torch" else torch.cuda.nvtx.range
head = llm.model_runner.model.lm_head
original_forward = head.forward

def marked_forward(x):
    with mark("lm_head"):
        return original_forward(x)

head.forward = marked_forward
```

```bash
ncu --profile-from-start off --nvtx --nvtx-include 'decode/lm_head' \
  --launch-count 1 --section LaunchStats --section SpeedOfLight \
  -o "./bf16-head" python -m scripts.profile_inference --mode cuda

ncu --import "./bf16-head.ncu-rep"
```

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/nsight-compute-lmhead-gemm.png' | relative_url }}"  loading="lazy">
  <figcaption>图 7：LMHead Nsight Compute 分析</figcaption>
</figure>

Kernel 执行时间长达 1ms，这符合 Nsight Systems 章节输出 CUDA Kernel 表格中第一行关于 `gemv2T_kernel_val` 的统计信息，LMHead 解释了异常离群值。DRAM Throughout 达到 96%，说明存在频繁的显存读写; Compute Throughout(SM) 看起来也很高，但这个指标只能说明 SM 很忙，无法回答它在忙什么，可以使用 `ncu-ui` 进一步分析 `bf16-head.ncu-rep` 日志。我们可以看到不同处理管线的的利用率，Pipe Lsu(Load/Store Unit) 为 70% 左右， 而 Pipe Fma(Float Multiply Add) 只有 11% 左右，说明 SM 忙于内存搬运。 

| 指标 | 数值 |
| --- | ---: |
| SM: Inst Executed Pipe Lsu [%] | 72.37 |
| SM: Issue Active [%] | 33.71 |
| SM: Inst Executed [%] | 33.60 |
| SM: Mio Inst Issued [%] | 25.36 |
| SM: Pipe Alu Cycles Active [%] | 21.09 |
| SM: Mio2rf Writeback Active [%] | 15.71 |
| SM: Pipe Fmaheavy Cycles Active [%] | 13.00 |
| SM: Pipe Fma Cycles Active [%] | 11.42 |
| SM: Inst Executed Pipe Cbu Pred On Any [%] | 6.21 |
| SM: Inst Executed Pipe Adu [%] | 3.72 |
| SM: Mio Pq Write Cycles Active [%] | 2.48 |
| SM: Mio Pq Read Cycles Active [%] | 2.48 |
| SM: Inst Executed Pipe Uniform [%] | 0.83 |

#### 解决方法

既然瓶颈在于显存上的权重搬运，那最直观的想法是如何减少权重搬运，量化提供了一种解决思路。

量化并非直接丢掉小数点，把 BF16 权重转为 INT8 权重，那样计算精度损失太严重。核心目的是减少权重搬运量，因此只需使用 INT8 存储权重，读取计算以后再通过反量化还原结果，是一种典型的计算换内存手段，这里采用的是 W8A16 量化。

每个词表行算一个对称量化 scale，

$$
scale = max(abs(w)) / 127
$$

再把 $round(w / scale)$ 限幅至 $[-127, 127]$。在线计算时，一个 Triton Program 负责几行词表，读入一段连续的 INT8 权重与向量 $x$，用 FP32 做乘加归约，然后乘 scale 写出 logits(该写法仅支持 batch=1)。

```python
@triton.jit
def lm_head_int8_kernel(
    X, W, S, Y, V: tl.constexpr, K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_K)
    x = tl.load(X + col, mask=col < K, other=0).to(tl.float32)
    w = tl.load(
        W + row[:, None] * K + col[None, :],
        mask=(row[:, None] < V) & (col[None, :] < K),
        other=0,
    ).to(tl.float32)
    scale = tl.load(S + row, mask=row < V, other=0)
    logits = tl.sum(w * x[None, :], axis=1) * scale
    tl.store(Y + row, logits, mask=row < V)
```

#### 验证

做三方面验证: **执行路径**、**量化质量**与**性能对比**。执行路径确认 Decode 阶段确实执行了 `lm_head_int8_kernel`; 量化质量衡量对 logits 分数造成的影响; 性能对比比较量化前后算子耗时。

**执行路径**直接使用 Torch Profiler 确认即可。

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/lm_head_int8_profiler.png' | relative_url }}"  loading="lazy">
  <figcaption>图 8：LMHead INT8 Kernel</figcaption>
</figure>


**量化质量**在预先定义的 32 条固定中英文 prompt 上评估，先由 BF16 生成 decode hidden ，再对每个 hidden 分别计算 BF16 和 INT8 logits 分数，使用 Top‑1 一致率、Top‑5 平均重合率以及 KL p95 评估量化造成的差异。

```python
"prompts": [
    "用三句话解释为什么同一个文件读第二遍通常更快。",
    "解释一段 Python 程序为什么不应该用可变列表作默认参数，并给出修复示例。",
    ......
    "Compare reading a large file line by line with loading its entire contents into memory.",
    "Rewrite this message in a warm professional tone: Send the updated slides before the end of today."
  ],
```

| 指标 | 实测结果 | 指标含义 |
|---|---:|---|
| Decode 样本数 | 383 步 | 使用同一个 hidden 对比 BF16 和 INT8 的 decode 步数 |
| Top‑1 一致率 | **99.74%（382/383）** | 两版预测的第一名 token 相同的步数占比 |
| Top‑5 平均重合率 | **99.32%（约 4.97/5）** | 每步计算两版前五名候选的交集比例，再对所有步取平均 |
| KL p95 | **0.00447** | 每步计算 BF16 到 INT8 的完整词表概率分布的 KL 散度，再取第 95 百分位。越小表示分布越接近 |

**性能对比**以 Decode 耗时与吞吐量作为评估指标，并使用 `ncu` 具体分析，可以看到  `lm_head_int8_kernel` 耗时直接减少了一半。

| 指标 | 量化前（BF16） | 量化后（INT8） |
| --- | ---: | ---: |
| Decode | 13.12 ms/step (15 steps) | 12.11 ms/step (15 steps) |
| Output | 16 tokens, 75.35 tok/s | 16 tokens, 81.08 tok/s |

<figure class="profiler-figure">
  <img src="{{ '/assets/images/performance-analysis-tools/lmhead-int8-ncu.png' | relative_url }}"  loading="lazy">
  <figcaption>图 9：LMHead INT8 NCU</figcaption>
</figure>

## 总结 

本篇仅对性能分析工具有一个初步了解，实际工程中如何应用它们更好的定位推理瓶颈，还有很长的路要走。