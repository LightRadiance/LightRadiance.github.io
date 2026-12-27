---
layout: post
title: Understanding Inference Engine Scheduling Logic (Part 2)
date: 2026-12-22
description: 深入理解推理引擎的调度逻辑（下）——Nano vLLM 与 Mini SGLang
tags: [AI Infra]
---

<link rel="stylesheet" href="{{ '/assets/css/nano-vllm-scheduling.css' | relative_url }}">
<script defer src="{{ '/assets/js/scheduling-compare-charts.js' | relative_url }}"></script>

[上篇]({% post_url 2026-12-19-understanding-inference-engine-scheduling-logic-part1 %})主要深入讨论了 Nano vLLM 和 Mini SGLang 的调度逻辑，本文基于这两个框架进行实验探究，来看看不同的调度逻辑在各种场景下的表现。

## 实验设置

为了剥离非调度因素的干扰，除文末的 8B 复检外，全文各阶段实验均在以下统一条件下运行。

| 控制项 | 统一配置 | 说明 |
| --- | --- | --- |
| 模型与精度 | Qwen3-0.6B (BF16) | 主实验统一模型 |
| 硬件环境 | RTX 3060 Laptop (6 GiB) | 单卡独占运行 |
| 运行时与算子后端 | Python 3.12 / PyTorch 2.8.0+cu128 | Nano 使用 FlashAttention 2 (2.8.3.post2)，Mini 使用 FlashInfer (0.7.2.post1) |
| 页粒度与预算 | page_size = block_size = 256，prefill_budget = 4096 | 锁定双引擎物理 KV 页数一致 |
| 执行模式 | Eager 模式、关闭 Overlap、ignore_eos = True | 关闭 CUDA Graph 与异步重叠调度 |
| SLO 定义 | TTFT ≤ 1000 ms 且 TPOT ≤ 50 ms | Goodput 统计满足 SLO 的有效请求吞吐（req/s） |
{: .nv-setup .nv-params }

## 基础实验

在正式对比调度策略前，先完成两项基础工作：检查两框架是否存在影响实验可靠性的边界 Bug，并校准单步推理基线。两者都是为了排除干扰因素对实验结论的影响。

### 推理框架检验

#### 实验说明

对齐 `page_size` = 256 并显式收紧 KV 容量后，两引擎可能暴露平时被大显存掩盖的边界缺陷。为避免框架自身 Bug 干扰后续对比，先从以下五个维度检验调度器与缓存管理器的正确性。

| 检验项 | 验证目的 |
| --- | --- |
| Page Boundary | 验证跨页分配、碎片竞争与精确页边界下不触发驱逐崩溃或死锁 |
| KV Exhaustion | 验证极小 KV 容量下多请求并发可全部完成且无页泄漏 |
| Prefix Sharing | 验证共享前缀引用计数准确，锁定前缀在驱逐压力下不被误回收 |
| Preemption Recovery | 验证抢占恢复后的生成结果与无抢占基线逐位一致 |
| Chunked Prefill | 验证分块 Prefill 与整块 Prefill 的生成结果逐位一致 |
{: .nv-setup }

#### 实验结果与结论

| 检验项 | 修复前 | 修复后 | 关键观测 |
| --- | :---: | :---: | --- |
| Page Boundary | FAIL | PASS | 修复前 Mini 触发 Cannot evict 崩溃与 1 页边界死锁 |
| KV Exhaustion | FAIL | PASS | 修复前 Mini 在极小 KV 下触发驱逐崩溃 |
| Prefix Sharing | PASS | PASS | 引用计数与驱逐保护正常，无泄漏 |
| Preemption Recovery | PASS | PASS | 抢占恢复后输出与基线一致 |
| Chunked Prefill | PASS | PASS | 分块与整块输出一致 |
| Random Stress Fuzz | — | PASS | 修复后 Mini 随机压力测试全部通过 |
{: .nv-setup }

修复前，Nano vLLM 相关用例全部通过，但 Mini SGLang 在 **Page Boundary** 与 **KV Exhaustion** 上暴露出两个问题：按 token 估算预留空间与按 `page_size` = 256 物理分配不匹配，导致高压力下触发 **Cannot evict 256/512** 崩溃，以及在精确 1 页边界处陷入死锁。

修复思路是将预留估算从 token 粒度统一为精确页级粒度。记输入长度为 $L_{\mathrm{in}}$、计划输出为 $L_{\mathrm{out}}$、已缓存长度为 $L_{\mathrm{cached}}$、页大小为 $P$，则完成所需最大 KV 长度 $L_{\max}$ 与未来需新占用的预留容量 $R_{\mathrm{kv}}$ 为：

$$
L_{\max} = L_{\mathrm{in}} + \max(L_{\mathrm{out}} - 1, 0)
$$

$$
R_{\mathrm{kv}} = \left(\left\lceil \frac{L_{\max}}{P} \right\rceil - \left\lceil \frac{L_{\mathrm{cached}}}{P} \right\rceil\right) \times P
$$

在 Mini SGLang 的 `PrefillManager` 中引入 `_estimate_reserved_tokens`，并同步修正 `DecodeManager.inflight_tokens` 的页级计算：

```python
def _estimate_reserved_tokens(self, pending_req: PendingReq, cached_len: int) -> int:
    """Exact page-aligned future KV tokens needed from cached_len to completion."""
    page_size = self.cache_manager.page_size
    max_kv_len = pending_req.input_len + max(pending_req.output_len - 1, 0)
    total_pages = div_ceil(max_kv_len, page_size)
    allocated_pages = div_ceil(cached_len, page_size)
    return max(total_pages - allocated_pages, 0) * page_size
```
{: .nv-snippet }

修复后，五项边界检验与随机压力 Fuzz 均全部通过完整性校验。

### 推理基线校准

#### 实验说明

两框架在执行链路与底层算子实现上存在差异，若不先校准绕过调度器后的单步推理耗时，后续端到端实验就无法区分收益来自调度策略还是单步执行效率。本实验绕过调度器，直接构造前向输入张量，分别测量并记录 CPU Prepare 与 GPU Forward 耗时，以建立单步推理基线。

| 校准维度 | 配置参数 | 说明 |
| --- | --- | --- |
| 计时方式 | 每点位预热 5 次、实测 20 次取 P50 | CUDA Event 计 GPU Forward，Wall-clock 计总 Step 耗时 |
| KV 池配置 | 锁定 36 页（9,216 tokens） | 大批量点位采用页索引复用，保持计算量与 KV 读取量一致 |
| Prefill 点位 | BS = 1，Seq Len ∈ {512, 2048, 4096} | 评估不同输入长度下的计算耗时 |
| Decode 点位 | BS ∈ {1, 32, 128} × Context ∈ {512, 2048, 8192} | 覆盖小、中、大批量与不同上下文长度 |
{: .nv-setup .nv-params }

#### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step1-prefill" aria-label="Prefill 各点位单步 P50 耗时及 Nano/Mini 比值"></figure>

<figure class="nv-scheduler" id="cmp-step1-decode" aria-label="Decode 各点位单步 P50 耗时及 Nano/Mini 比值"></figure>

从实测拆分来看，两者的 CPU Prepare 开销在所有点位上均低于 0.9 ms（占单步耗时 < 4%），因此单步推理耗时的大头（> 96%）集中在 GPU 前向与算子执行。整体上 Mini SGLang 在几乎所有点位上都更快，且 Nano / Mini 耗时比值呈现出先降后升的规律：

- **Prefill 阶段**：Mini SGLang 稳定快 **7%～12%**（比值 1.07×～1.12×）。
- **Decode 阶段**：小批量时由 kernel launch 开销主导，Mini 快 **1.61×～2.46×**；中批量进入 GEMM 与计算主导区，两者几乎持平（**0.95×～1.08×**）；大批量长上下文转入 Attention 显存带宽主导区，Mini 再度拉开 **1.52×～2.09×** 差距。

由于 GPU 前向占主导，上述单步差距主要源于：

1. **Attention 后端**：Nano vLLM 使用 FlashAttention 2；Mini SGLang 使用 FlashInfer。
2. **周边算子**：Nano vLLM 以纯 PyTorch + `@torch.compile` 融合；Mini SGLang 直接调用 FlashInfer 与自带手写 CUDA 融合算子。
3. **调用开销**：Nano vLLM 走标准 PyTorch 调度链路；Mini SGLang 通过轻量 FFI 绑定压低 CPU 发射延迟。

这三点也很好解释了 Prefill 和 Decode 中比值的变化规律。

Mini SGLang 拥有天然的单步执行优势，因此后续任何场景下若 Nano vLLM 实现 Goodput 反超，均可认为调度策略优势克服了单步执行劣势。

## 对比实验

### 前置

真实服务中，用户传入的 `max_tokens` 往往远大于模型实际生成的长度。为了量化“长度高估”对两种准入策略的影响，本实验在两框架内部将 `max_tokens` 拆分为 `declared_max_tokens` 与 `actual_max_tokens` 两个参数。

理论上，Nano vLLM 采用按需分配，声明长度不应影响其运行；Mini SGLang 依据声明长度做预留，高估倍率越大，预留占用的槽位越多。在正式对比前，先对该改动做一次自检，实验设置及实验结果如下。

| 参数 | 配置值 | 说明 |
| --- | --- | --- |
| 请求流 | Open-loop 泊松到达，24 reqs，QPS = 8.0 | 泊松到达下请求间隔服从指数分布；QPS 为每秒到达请求数，无前缀共享 |
| 输入与真实输出长度 | prompt = 256，actual_output_len = 64 | 模型实际生成固定停在 64 tokens |
| declared_max_tokens | 1× (64)、2× (128)、4× (256)、8× (512) | 扫描不同高估倍率 |
| KV 容量 | 64 页（16,384 tokens） | 宽松容量，排除抢占干扰 |
{: .nv-setup .nv-params }


| 引擎 | declared 倍率 | 实际输出精确一致 | 总耗时 (s) | TTFT P50 (ms) | Peak Reserved KV (tok) | 抢占数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Nano vLLM | 1× (64) | 是 | 2.899 | 27.87 | 0 | 0 |
| Nano vLLM | 2× (128) | 是 | 2.964 | 29.78 | 0 | 0 |
| Nano vLLM | 4× (256) | 是 | 2.959 | 29.48 | 0 | 0 |
| Nano vLLM | 8× (512) | 是 | 2.954 | 30.46 | 0 | 0 |
| Mini SGLang | 1× (64) | 是 | 2.457 | 23.59 | 512 | 0 |
| Mini SGLang | 4× (256) | 是 | 2.411 | 20.96 | 768 | 0 |
| Mini SGLang | 8× (512) | 是 | 2.417 | 23.89 | 3,328 | 0 |
{: .nv-setup }

Nano vLLM 在 1× → 8× 下耗时波动 < 2.2%、Reserved KV 恒为 0；Mini SGLang 的 Peak Reserved KV 从 512 增至 3,328 tokens，符合预期。

### 乐观准入 vs 保守准入

#### 实验说明

本实验聚焦两框架最核心的调度分歧：Nano vLLM 的**乐观准入 + 运行期抢占**，与 Mini SGLang 的**保守准入 + 零抢占**。

| 参数 | 配置值 | 说明 |
| --- | --- | --- |
| 请求流 | Open-loop 泊松到达，40 reqs，QPS = 10.0 | prompt_len = 256（无前缀共享） |
| 真实输出分布 | Fixed：100% @ 200；Bimodal：80% @ 50 + 20% @ 800 | 两种分布均值为 200 tokens |
| declared_max_tokens 倍率 | 1× (Oracle)、2× (≥400)、4× (≥800)、8× (≥1600) | 控制长度高估程度 |
| KV 容量三档 | Tight：16 页 (4K)；Medium：32 页 (8K)；Loose：64 页 (16K) | 覆盖不同显存压力 |
{: .nv-setup .nv-params }

#### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step2-heatmap" aria-label="Fixed 与 Bimodal 分布下 Goodput_Nano / Goodput_Mini 二维热力矩阵"></figure>

图中清晰呈现出二维性能反转边界。

**精确预估长度下保守准入占优**，Fixed 1× 时 Mini SGLang 的 Reserved KV 几乎为 0，同时不存在运行期抢占重算，叠加单步执行优势，Goodput 领先 Nano **2.9×～3.5×**; 

**高估倍率使保守准入逐渐劣势**，当 Mini SGLang 的逻辑预留 Reserved KV 占比超过 **30%** 时，大量物理 KV 被空锁，有效并发降低。此时 Nano vLLM 即使承受重算代价，Goodput 仍实现 **1.2×～7.0×** 反超; 

**Bimodal 下的反转取决于 KV 余量**，在 Tight / Medium 下，KV 总量有限，少数长尾请求就会挤占大部分预算并阻塞短请求；而在 Loose 下，KV 足以同时容纳长短请求，且占 80% 的短请求会很快完成并释放预留。

### 突发流量测试

#### 实验说明

Nano vLLM 与 Mini SGLang 默认都采用严格的 **Prefill-First** 策略，只要等待队列中有可调度的 Prefill，就会优先执行而暂停正在 Decode 的请求。本实验在 Decode 生成流中注入突发长上下文请求，量化该策略对生成流畅度的影响。

| 参数 | 配置值 | 说明 |
| --- | --- | --- |
| KV 与长度配置 | num_pages = 80 (20,480 tok)，max_model_len = 8448 | declared = 1× 精确长度 |
| 稳态交互流 | 4 reqs，输入 128 → 输出 512 | t = 0.0 / 0.2 / 0.4 / 0.6s 到达，无前缀共享 |
| 突发长上下文流 | 输入 8192 → 输出 64（自 t = 1.2s 开始到达） | 单条需 2 步 4096-tok Prefill 分块与 33 页 KV |
| 扫描维度 | 突发规模（同时到达）：0 / 1 / 2 / 4；到达速率（固定 4 条）：0.5 / 1.0 / 2.0 / ∞ req/s | 观测 ITL Max、ITL P99、TPOT P99 与突发 TTFT |
{: .nv-setup .nv-params }

#### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step3-size" aria-label="按突发规模扫描的交互流 ITL Max 与 ITL P99 对比"></figure>

<figure class="nv-scheduler" id="cmp-step3-rate" aria-label="按突发到达速率扫描的交互流 ITL Max 与 ITL P99 对比"></figure>

一旦 2 条及以上 8K 突发请求同时到达，或到达间隔短于单条 Prefill 耗时导致请求堆叠，调度器就会连续执行 4 步 Prefill 分块，使所有在跑交互请求同步停顿 **1.42～1.61 s**；而由于长输出下偶发卡顿占比极低，ITL P99 与 TPOT P99 全程仍保持在 32 ms 以内，掩盖了这一停顿。两个推理引擎均存在此问题。

### 真实数据集测试

#### 实验说明

为了检验前述机制在真实流量分布下的表现，本实验回放两条公开线上轨迹——**Qwen Bailian Trace** 与 **Mooncake Conversation Trace**。

数据集字段与本实验用途对照如下。

| 字段名 | Mooncake Conversation | Qwen Bailian (16 粒度) | 含义与本实验用途 |
| --- | :---: | :---: | --- |
| timestamp | 有（ms） | 有（s） | 真实到达时间戳，按 qps_scale 缩放生成 Open-loop 到达时间 |
| input_length | 有 | 有 | 真实输入长度，截断至 max_model_len |
| output_length | 有 | 有 | 真实输出长度，作为 actual_output_len（及 1× 声明长度） |
| hash_ids | 有（每块 512 tok） | 有（每块 16 tok） | 脱敏前缀哈希列表，确定性映射为合成 token 块以还原前缀复用 |
| chat_id / parent_chat_id / turn / type | 无 | 有 | 仅记录，未参与调度 |
{: .nv-setup }

两条轨迹的回放窗口与实验参数如下。

| 参数 | Qwen Bailian Trace | Mooncake Conversation Trace |
| --- | :---: | :---: |
| 样本窗口与原生 QPS | 前 500 条连续请求（2.99 req/s） | 前 500 条连续请求（3.03 req/s） |
| KV 池与长度上限 | num_pages = 64 (16,384 tok)，max_model_len = 4096 | 同左 |
| 截断比例与均长 | 截断 13.6%，均输入 1236 / 均输出 323 | 截断 73.2%，均输入 3190 / 均输出 333 |
| 扫描变量（QPS 倍率） | 0.40× / 0.55× / 0.75× / 1.00× / 1.50× / 2.50× | 0.35× / 0.55× / 0.85× / 1.25× |
{: .nv-setup }

注：本节采用 1× 精确声明长度，重点观察真实前缀共享与高负载队列堆积下的端到端表现。

#### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step4-bailian-latency" aria-label="Qwen Bailian 轨迹下 TTFT P99 与 TPOT P99 随 QPS 变化曲线"></figure>

<figure class="nv-scheduler" id="cmp-step4-bailian-capacity" aria-label="Qwen Bailian 轨迹下 SLO Goodput 与持续吞吐随 QPS 变化曲线"></figure>

<figure class="nv-scheduler" id="cmp-step4-mooncake-latency" aria-label="Mooncake 轨迹下 TTFT P99 与 TPOT P99 随 QPS 变化曲线"></figure>

<figure class="nv-scheduler" id="cmp-step4-mooncake-capacity" aria-label="Mooncake 轨迹下 SLO Goodput 与持续吞吐随 QPS 变化曲线"></figure>

<figure class="nv-scheduler" id="cmp-step4-timeseries-queue" aria-label="Bailian 2.5 倍高负载下的队列长度与抢占事件时序诊断"></figure>

<figure class="nv-scheduler" id="cmp-step4-timeseries-kv" aria-label="Bailian 2.5 倍高负载下的 KV Cache 构成拆分时序诊断"></figure>

- **服务容量与延迟**：在精确长度下，Mini SGLang 在两条真实轨迹上均保持明显优势——Bailian 饱和拐点处 Goodput 达到 Nano 的 **2.7×～5.2×**，Mooncake 上持续吞吐高出 **33%**，且两条轨迹的 TPOT P99 与高负载 TTFT P99 均显著更低。此外，Mooncake 因平均输入长达 3,190 tokens，即便在最低档也已超出硬件配置的处理能力，因此其 Goodput 全程接近于 0。
- **高负载队列与 KV 行为**：从 Bailian 2.5× 时序图可见，Nano 的 Active KV 长期贴近 16K 上限并累计触发 135 次抢占，队列排空耗时更长；Mini 依托 Reserved KV 留出缓冲，257.8s 即完成全部请求。

## 调度逻辑优化

### 问题及优化思路

前文突发流量测试暴露了两个引擎的共性问题：严格的 Prefill-First 策略在长 Prompt 集中到达时，会持续独占多个调度步，使在跑的 Decode 请求发生秒级停顿。

优化时只需在两引擎的调度器中引入一个变量 `max_consecutive_prefill`（记为 N）：

- **N = 0**（记为 ∞）：保持原始严格 Prefill-First；
- **N ≥ 1**：记录连续执行 Prefill 的步数，每连续执行 N 步 Prefill 后，只要当前存在运行中的 Decode 请求，下一步强制穿插 1 步 Decode，再清零计数器。

### 实验说明

扫描 N ∈ {1, 2, 4, 8, ∞}，在三组负载上构建 TTFT – ITL Max 帕累托前沿，衡量压低最大停顿的收益与首字延迟的代价。

| 实验组 | 负载来源 | 特有参数设置 |
| --- | --- | --- |
| step3_b4096 | Step 3 burst_4_sim（4 交互 + 4×8K 突发） | num_pages = 80，max_model_len = 8448，prefill_budget = 4096（单波 4 块） |
| step3_b2048 | 同上 | prefill_budget = 2048（预算减半，单波 8 块，完整覆盖 N = 1/2/4/8） |
| bailian_knee | Step 4 Bailian 前 200 条 @ 0.55× (1.64 QPS) | num_pages = 64，max_model_len = 4096，prefill_budget = 4096 |
{: .nv-setup }

### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step5-b4096" aria-label="突发负载 budget=4096 下 TTFT P99 与 ITL Max 帕累托前沿"></figure>

<figure class="nv-scheduler" id="cmp-step5-b2048" aria-label="细粒度突发负载 budget=2048 下 TTFT P99 与 ITL Max 帕累托前沿"></figure>

<figure class="nv-scheduler" id="cmp-step5-bailian" aria-label="Bailian 饱和拐点下 TTFT P99 与 ITL Max 帕累托前沿"></figure>

- **突发负载下收益显著**：在 step3_b4096 上，N = 2 将双引擎 ITL Max 压降约 **50%**，N = 1 压降 **68%～69%**；在更细粒度的 step3_b2048 上，N = 1 进一步压降 **81%～82%**，而横轴的突发 TTFT P99 相对变化较小。
- **高抢占场景的边界**：在 bailian_knee 上，0 抢占的 Mini SGLang 叠加 N = 1 后，ITL Max 下降 **58.7%**；而 Nano vLLM 触发了 23～30 次抢占，即便 N = 1 已将连续 Prefill 压到 1 步，ITL Max 仍停留在 1.6～2.3 s，意味着在高频抢占下，被抢占请求的排队重算主导了长停顿，单纯穿插 Decode 无法很好解决。

## Qwen3-8B 关键点复检

### 实验说明

主实验基于 Qwen3-0.6B 与单卡 RTX 3060 完成。为排除小模型规模带来的偏差，本节切换至 Qwen3-8B (BF16) 与 RTX 4090，保持相同的调度对齐参数，对前文核心结论进行关键点复检。

| 点检项 | 对应主实验 | 8B 点检参数配置 |
| --- | --- | --- |
| 复检 A（准入反转） | Step 2 | Fixed 200，20 reqs，QPS = 2.5，prompt = 256，Tight(16p) / Medium(32p) × 1× / 4× / 8× |
| 复检 B（公平调度） | Step 3 & Step 5 | burst_4_sim（4 交互 + 4×8K 突发），num_pages = 80，max_model_len = 8448，扫描 N ∈ {1, 2, ∞} |
| 复检 C（轨迹拐点） | Step 4 | Qwen Bailian 前 80 条，num_pages = 64，max_model_len = 4096，缩放 0.35× (0.98 QPS) 与 0.70× (1.97 QPS) |
{: .nv-setup }

### 实验结果与结论

<figure class="nv-scheduler" id="cmp-step6-a" aria-label="Qwen3-8B 点检 A 准入反转 Output 吞吐对比"></figure>

<figure class="nv-scheduler" id="cmp-step6-b" aria-label="Qwen3-8B 点检 B 公平调度 ITL Max 压降对比"></figure>

<figure class="nv-scheduler" id="cmp-step6-c" aria-label="Qwen3-8B 点检 C Bailian 拐点持续吞吐对比"></figure>

三组点检的趋势与 Qwen3-0.6B 一致：

- **准入反转复现**：1× 精确长度下 Mini SGLang 输出吞吐领先近 **2×**; 随着高估倍率升至 8×，Nano 在 Tight（1.35×）与 Medium（1.07×）上均实现反超。
- **公平调度收益放大**：8B 单步 Prefill 耗时更长，基线停顿高达 **2.81～2.88 s**; 启用 N = 2 降至 1.47～1.51 s，N = 1 降至 0.77～0.83 s。
- **真实轨迹趋势一致**：Bailian 0.35× / 0.70× 精确长度下，Mini SGLang 持续吞吐高出 **1.58×～1.96×**，TPOT P99 约为 Nano 的一半。

## 总结

围绕 Nano vLLM 与 Mini SGLang 的对比实验表明，推理引擎的调度优劣并不存在绝对答案，视场景而论，这里面更多的是权衡的艺术。至此，上篇拆解的调度机制，在真实硬件与实验中找到了对应的性能表现与适用边界。
