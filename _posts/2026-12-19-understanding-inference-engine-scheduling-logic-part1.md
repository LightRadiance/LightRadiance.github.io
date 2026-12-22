---
layout: post
title: Understanding Inference Engine Scheduling Logic (Part 1)
date: 2026-12-19
description: 深入理解推理引擎的调度逻辑（上）——Nano vLLM 与 Mini SGLang
tags: [AI Infra]
---

编写这篇博客的时候，我在想应该怎样去讲解推理引擎对于请求的调度逻辑。

在 [**Learning Diary of Nano vLLM**]({% post_url 2026-11-17-learning-dairy-of-nano-vllm %}) 中，我通过拆解代码各个模块和整体运行逻辑来建立对推理引擎的基本认知，但如果以同样的方式去介绍调度逻辑，恐怕会变成一篇繁琐冗长的代码介绍，很难建立起对调度逻辑的整体认识。

所以我想先从一个请求的生命周期讲起，再用四个真实请求的轨迹回放调度过程，对照代码解释其中的关键决策。以 Nano vLLM 作为主线理解调度逻辑中的关键概念，再与 Mini SGLang 进行对照，由此可以对推理引擎的调度逻辑建立一些通识。

## 1. Nano vLLM 调度逻辑

<link rel="stylesheet" href="{{ '/assets/css/nano-vllm-scheduling.css' | relative_url }}">
<script defer src="{{ '/assets/js/nano-vllm-scheduling.js' | relative_url }}"></script>

### 1.1 调度模型

#### 一次推理循环

在 Nano vLLM 中，`LLMEngine.step()` 每执行一次，就推进一个调度步。

```python
seqs, is_prefill = self.scheduler.schedule()
token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)
```
{: .nv-snippet }

<figure class="nv-scheduler" id="nv-cycle" aria-label="每轮先由调度器选择请求和计算量，再执行模型，最后更新请求状态并释放已完成请求的资源，进入下一轮。"></figure>

`seqs` 是本轮选中的请求，`is_prefill` 表示这一批请求执行哪种计算。

- **Prefill** 为尚未缓存的上下文计算 KV。新请求的输入可以分多轮处理，最后一轮会生成第一个输出 token。
- **Decode** 复用已有的 KV，每个选中的请求用上一步生成的 token 作为输入，再生成一个 token。

#### 请求的生命周期

引擎每一轮都重复上面的三步。如果只跟踪一个请求，它会经历哪些状态？

Nano vLLM 用一个 `Sequence` 表示一个请求。新请求先进入 `waiting` 队列，完成 Prefill 后进入 `running` 队列。通常，生成结束标记（EOS）或达到输出长度上限时，请求进入 `FINISHED`，调度器释放它持有的 KV 块。

<figure class="nv-scheduler" id="nv-lifecycle" aria-label="请求的生命周期"></figure>

看左边的两个回路，**请求参与了计算，状态却没有改变**。分块 Prefill 只算完一部分输入时，请求仍处于 `WAITING`。Decode 生成一个 token 后，如果还没达到停止条件，请求就留在 `RUNNING`。

图中橙色的箭头表示抢占。被抢占的请求带着已经生成的 token 回到 `waiting` 队首。等它再次被选中，调度器会先检查还有多少 KV 可以复用，再安排剩余的 Prefill。

#### 请求的计算进度

如果一个请求连续两轮都处于 `WAITING`，如何知道它算到了哪里？下图以一次分块 Prefill 为例，画出了 `schedule()` 返回时 `Sequence` 上三个计数的关系。

<figure class="nv-scheduler" id="nv-tokens" aria-label="分块 Prefill 进度示意。num_tokens 是当前序列总长度，其中已缓存的部分为 num_cached_tokens，本轮计划计算的部分为 num_scheduled_tokens，其余留到后续调度。"></figure>

整条色带表示当前序列长度 `num_tokens`，包括原始输入和已经生成的 token。浅紫色是已有 KV 的部分，深紫色是本轮计划计算的部分，灰色则留给后续调度。

本轮算完后，`postprocess()` 把 `num_scheduled_tokens` 加到 `num_cached_tokens` 上，再把本轮计数清零。下一轮看进度条时，刚才的深紫色就并入了浅紫色。

### 1.2 调度实验设置

#### 请求数据来源

从 Mooncake 的线上对话轨迹中抽取四个请求，按原文件中的顺序记为 A、B、C、D。回放从空缓存开始，每个调度步将模拟时钟推进 500 ms。表中的长度和计算量都以 token 为单位。[原始轨迹](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/traces/conversation_trace.jsonl)

| 请求 | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| 轨迹行号 | 4 | 6 | 11 | 14 |
| 到达时间 (ms) | 0 | 0 | 3,000 | 3,000 |
| 入队时的步号 | 1 | 1 | 7 | 7 |
| 输入长度 | 2,290 | 4,834 | 13,544 | 2,012 |
| 输出长度 | 316 | 173 | 71 | 354 |
| 前缀命中长度 | 0 | 512 | 512 | 512 |
| Prefill 计算量 | 2,290 | 4,322 | 13,032 | 1,500 |
| 输入逻辑块数(前缀命中+新分配) | 0+9 | 2+17 | 2+51 | 2+6 |
{: .nv-setup .nv-requests }

Mooncake 每 512 个 token 记录一个前缀哈希。这四个请求的第一个哈希相同，回放用占位 token 还原这段共享前缀。A 最先完成 Prefill，B、C、D 随后各复用 512 个 token。[轨迹格式说明](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md)

表中 **Prefill 计算量**只统计生成首个输出 token 前需要计算的输入。

#### 调度器参数

| 参数 | 取值 | 含义 |
| --- | ---: | --- |
| `kvcache_block_size` | 256 | 每个 KV 块能容纳的 token 数 |
| `num_kvcache_blocks` | 83 | KV Cache 的物理块总数 |
| `max_num_batched_tokens` | 4,096 | 每轮 Prefill 的 token 上限，只计本轮新计算的部分 |
| `max_num_seqs` | 16 | 每轮最多选入 batch 的请求数 |
{: .nv-setup .nv-params }

每个请求的 `max_tokens` 取表中的输出长度，并设置 `ignore_eos=True`，生成到指定长度再结束。

### 1.3 调度演示

#### 整体调度逻辑

横轴选取了 422 轮调度中的关键步，两个队列都从上往下读(从队首至队尾)。拖动滑块或点击交互按钮，能看到调度过程中队列的变化情况，Prefill、Decode 的执行以及抢占的发生，演示动画几乎涵盖了所有的调度逻辑。

<figure class="nv-scheduler" id="nv-paths" aria-label="请求与调度队列回放"></figure>

- **第 1 步，只有 A 进入 `running`。** A 用掉 2,290 个 token 的预算，剩下的 1,806 个放不下整个 B。调度器只允许对本轮的第一个请求分段做 Prefill，因此 B 留在 `waiting`。
- **第 2～3 步，B 分两轮完成 Prefill。** 第 2 步的进度条从左到右分为三段，浅紫色是复用 A 的 512 个 token，深紫色是本轮计算的 4,096 个，灰色是剩余的 226 个。第 3 步算完最后 226 个，B 才进入 `running`。
- **第 22 步，D 被抢占。** A 需要一个新的 KV 块，但空闲块已用完。调度器将 D 从 `running` 队尾移到 `waiting` 队首，释放它独占的块。
- **第 81 步，D 重新进入 `running`。** 第 80 步 C 完成并释放了足够的空间。D 的原始输入加上已生成的 12 个 token，共 2,024 个，其中 1,280 个可复用。D 重新计算剩余的 744 个后排到 A、B 身后，第 82 步恢复 Decode。

#### 抢占

第22步时，A 的前 9 个块刚好写满，再写一个 token 就需要新块。此时空闲块为零，调度器从 `running` 队尾取出 D，释放它的块引用，再把它放回 `waiting` 队首。

<figure class="nv-scheduler" id="nv-handoff" aria-label="抢占 D 前后的物理块归属"></figure>

#### 可复用的前缀缓存

每个像素图案表示一个 64 位前缀哈希，这里每一个哈希都包含从起始至本块的整个前缀信息。第 23 步命中的 7 个块中，2 个仍在使用，另外 5 个已经回到空闲队列。D 还需要一个尾块，正好差一块。

<figure class="nv-scheduler" id="nv-hashes" aria-label="D 重新申请 KV 块时的前缀匹配"></figure>

等待期间，C 和 B 先后取走了 #81 和 #80。第 80 步，C 完成并释放了足够的空间。第 81 步，D 还能复用前 5 块的 1,280 个 token，剩下 744 个 token 需要重新做 Prefill。

### 1.4 代码关联

这里通过代码来回答 1.3 节调度演示中出现的几个关键行为。

#### 请求与 KV 块的对应关系

把动画停在第 2 步结束时。B 还在 `waiting` 队列里，它已经占用 KV Cache 了吗？

<figure class="nv-scheduler" id="nv-structure" aria-label="第 2 步结束时，Scheduler 的 running 队列里有 A，waiting 队列里有 B。两个 Sequence 的块表都引用了 BlockManager 管理的 0 号和 1 号块。A 独占 2 至 8 号块，B 独占 9 至 25 号块。"></figure>

答案是肯定的，**B 已经独占了 17 个物理块，并与 A 共享了 2 个块。** 沿着图中的箭头，可以看到四个类各自负责什么。

- **`Scheduler`** 先调用 `can_allocate()` 检查块是否足够，确认本轮能调度 B 后，再调用 `allocate()` 为它分配物理块。
- **`Sequence`** 用块表 `block_table` 按逻辑块的顺序存放物理块号。B 的前三项是 [0, 1, 9]，所以它的第 3 个逻辑块对应物理块 #9。
- **`BlockManager`** 管理 83 个物理块，负责查找可复用的前缀、分配和回收块。第 2 步，它让 B 复用 A 的 #0 和 #1，再从空闲队列取出 #9 到 #25，填好 B 的块表。
- **`Block`** 记录单个物理块的块号、引用计数和前缀哈希等信息。A 和 B 都引用了 #0 和 #1，这两个块的 `ref_count` 都是 2。#9 只有 B 在用，`ref_count` 为 1。

因此，B 的 19 个逻辑块在第 2 步就都有了对应的物理块。第 3 步只需沿用这张块表，算完剩下的 226 个 token。

#### 分块 Prefill 与调度优先级

##### 第 1 步，剩下的 token 预算为什么不给 B？

`schedule()` 用 `remaining` 表示剩余预算，`num_tokens` 表示当前请求还需要计算的 token 数。

```python
if remaining < num_tokens and scheduled_seqs:
    break
```
{: .nv-snippet }

轮到 B 时，A 已经入选，但还没执行 Prefill，B 暂时查不到那 512 个共享 token。此时 $$剩余 token 预算(1,806) < B 需要计算的 token 数(4,834)$$，且 `scheduled_seqs` 里已有 A，于是触发 `break`。到第 2 步，B 是本轮第一个请求，即使预算仍然不够，也能先算一部分。

##### 第 2～3 步，B 何时从 waiting 移到 running？

第 1 步结束时，调度器为 A 已写满的块登记了前缀哈希。第 2 步，B 命中前两个块，起始的 `num_cached_tokens` 就是 $$2 × 256 = 512$$。

```python
seq.num_scheduled_tokens = min(num_tokens, remaining)
num_batched_tokens += seq.num_scheduled_tokens
if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
    seq.status = SequenceStatus.RUNNING
    self.waiting.popleft()
    self.running.append(seq)
```
{: .nv-snippet }

`schedule()` 在模型执行前就能判断本轮能否算完 B 的输入。第 2 步还差 226 个 token，第 3 步将这 226 个 token 全部排入本轮，调度器随即把 B 从 `waiting` 队首移到 `running` 队尾。

| 步号 | 已缓存 | 本轮计算 | 剩余 | B 的队列 |
| --- | ---: | ---: | ---: | --- |
| 2 | 512 | 4,096 | 226 | `waiting` |
| 3 | 4,608 | 226 | 0 | `running` |
{: .nv-setup .nv-progress }

注意第 3 步的 4,608。它包含复用 A 的 512 个 token 和 B 上一步自己算完的 4,096 个 token。

##### 第 2～3 步，为什么 A 暂停了生成？

`Scheduler.schedule()` 先尝试从 `waiting` 中选取请求。在进入 Decode 分支之前，有这样一个判断。

```python
if scheduled_seqs:
    return scheduled_seqs, True
```
{: .nv-snippet }

第 2、3 步的 `scheduled_seqs` 里都有 B，触发了提前返回。此时 A 虽然在 `running` 中，调度器却根本没有遍历这个队列。直到第 4 步，`scheduled_seqs` 在这里仍为空，调度器才进入 Decode 分支，一起处理 A 和 B。

#### 请求的抢占与恢复

##### 第 22 步，为什么抢占的是 D？

第 21 步结束时，A 的前 9 个块刚好存满了 $$9 × 256 = 2,304$$ 个 token 的 KV。第 22 步要写入第 2,305 个 token 的 KV，A 请求需要再申请一块。然而此时没有空闲块，`can_append(A)` 返回 `False`。

```python
seq = self.running.popleft()
while not self.block_manager.can_append(seq):
    if self.running:
        self.preempt(self.running.pop())
    else:
        self.preempt(seq)
        break
```
{: .nv-snippet }

在 Decode 循环中，调度器用 `popleft()` 从队首取出 A，再用 `pop()` 从队尾取出 D。`preempt()` 释放 D 对各块的引用，用 `appendleft()` 把 D 放回 `waiting` 队首。D 独占的 6 个块回到空闲队列，A 取走 #82，还剩 5 个。Nano vLLM 释放块时对 KV、哈希和映射信息采用惰性更新机制，保证最大复用性。

##### 第 23 步，D 命中了 7 个块，为什么还要等？

`can_allocate()` 用 `num_cached_blocks` 记录命中了多少块，用 `num_new_blocks` 记录要从空闲队列取多少块。前者从 0 开始增加，后者从 D 所需的 8 个块开始递减。

```python
num_cached_blocks += 1
if block_id in self.used_block_ids:
    num_new_blocks -= 1
```
{: .nv-snippet }

命中的 7 个块中，只有 #0 和 #1 仍被其他请求占用，可以直接共享。其余 5 个虽保留着 KV，却都在空闲队列里，D 必须重新取回它们，再为尾块取 1 个。

因此，**命中 7 个块，仍要从空闲队列取出 6 个块**。当前只有 5 个，`can_allocate()` 返回 -1。这一轮没有选中任何 Prefill 请求，A、B、C 继续执行 Decode。

##### 第 81 步，D 恢复时为什么只剩 5 个块可复用？

一个块的引用计数降到 0 时，块管理器会把它放回空闲队列，保留原有的哈希映射。直到这个块被分配给新的内容，旧映射才会被清理，也就是前文提及的惰性更新机制。第 35 步 C 取走了 #81，第 38 步 B 又取走了 #80，D 因此少了两个可复用的块。

第 80 步 C 完成后，空闲块增至 55 个。第 81 步，`can_allocate()` 从头匹配 D 的前缀。从第二块起，计算哈希时会带上前一个块的哈希。查不到块号或块内的 token 不一致，匹配就停止。

```python
h = self.compute_hash(token_ids, h)
block_id = self.hash_to_block_id.get(h, -1)
if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
    break
```
{: .nv-snippet }

D 依次命中 #0、#1、#77、#78、#79。第 6 个逻辑块原来对应 #80，旧映射已经失效，匹配到此为止。

抢占时 D 保留了已生成的 12 个 token。此时上下文长度为 $$2,012 + 12 = 2,024$$，复用前 5 个块后，只需重新计算 $$2,024 − 5 × 256 = 744$$ 个 token。D 在第 81 步完成 Prefill，回到 `running` 队尾，第 82 步又和 A、B 一起执行 Decode。

### 1.5 从调度结果到模型输入

到这里，调度器已选出本轮要计算的 `seqs`，也分配了物理块。但回到 1.1 节推理循环的第二行，`model_runner.call("run", seqs, is_prefill)` 面对的是 `Sequence` 对象，而模型接收张量。

以第 3 步的 B 为例：它的输入共有 4,834 个 token，本轮模型只接收最后 226 个，前面的 4,608 个分散在 18 个不连续的物理块里。要把这批请求送进模型，并让每一层 Attention 算对结果，`ModelRunner` 需要三种张量：

- **算什么**：直接传给模型的 `input_ids` 和 `positions`。
- **新 KV 写到哪**：通过 `set_context()` 交给各层的 `slot_mapping`。
- **历史 KV 从哪读**：同样放进上下文的 `block_tables` 和有效长度（Prefill 用 `cu_seqlens_*`，Decode 用 `context_lens`）。

下文仍沿用 A、B、C、D 的回放数据，位置、块号与下标均从 0 开始，用 B[4608] 表示 B 在位置 4,608 上的 token。

#### KV 寻址：从逻辑位置到槽号

回放中有 83 个物理块、每块 256 个 token，单卡 KV Cache 的形状为 [2, L, 83, 256, H, D]（分别对应 K/V、层数、物理块数、块大小、KV 头数和头维度）。初始化时，每层 Attention 各自切出自己那一层的 `k_cache` 和 `v_cache`。

固定一层后，把「物理块号」和「块内偏移」这两维展平，每个位置就对应一个一维编号 **slot**：slot = 物理块号 × 256 + 块内偏移。取出一个槽位，就是单个 token 在该层的 K、V（形状各为 [H, D]），所有层复用同一套槽号。

<figure class="nv-scheduler" id="nv-slots" aria-label="第 3 步 B 的位置、块表、物理块和 KV 槽号"></figure>

由于逻辑块映射到物理块时并不要求连续，**请求里相邻的两个 token，槽号完全可以跳跃**。把本轮所有输入 token 的槽号按顺序排成一维数组，就得到了 **`slot_mapping`**。通过该变量，我们可以将本轮新计算的 KV cache 快速写入相应的物理槽内。

接下来看 `ModelRunner` 如何把一整批请求打包进张量，由于 Prefill 和 Decode 的输入形态不同，代码分成 `prepare_prefill()` 和 `prepare_decode()` 两条路径。

#### Prefill 输入：变长片段拼成一维

Prefill 的特点是**变长**：同一批里，各请求已缓存的前缀长度不同，本轮要计算的 token 数也不同。Nano vLLM 不做 padding，而是直接跳过各请求已缓存的部分，把待计算的片段首尾拼成一条一维输入。

```python
start = seq.num_cached_tokens
seqlen_q = seq.num_scheduled_tokens
end = start + seqlen_q
seqlen_k = end
input_ids.extend(seq[start:end])
positions.extend(range(start, end))
```
{: .nv-snippet }

拼接之后，虽然多个请求混在了一条 `input_ids` 里，但每个 token 仍保留它在原请求中的 `positions`（供位置编码使用），对应的写入槽号也按相同顺序排进 `slot_mapping`。

剩下的问题是边界——拼成一维后，Attention 怎么知道哪一段属于哪个请求以及每个请求要读取的 KV cache 长度是多少？答案是两组从 0 开始的累计长度：

- `cu_seqlens_q` 标出各请求在本轮输入中的边界；
- `cu_seqlens_k` 标出各请求计入已缓存前缀后的完整 KV 边界。

<figure class="nv-scheduler" id="nv-pack" aria-label="Prefill 输入拼接、累计长度和槽号查询"></figure>

以同时调度 C 和 D 的第 10 步为例：C 贡献 744 个新 token，D 贡献 1,500 个，拼成长度 2,244 的一维输入，于是 `cu_seqlens_q` 为 [0, 744, 2244]。加上各自已缓存的前缀后，C 和 D 的完整 KV 长度分别为 13,544 和 2,012，于是 `cu_seqlens_k` 为 [0, 13544, 15556]。此外还会传出各段最大长度 `max_seqlen_q`（1,500）和 `max_seqlen_k`（13,544），以及用于索引历史 KV 的 `block_tables`。这样两段在同一次前向中并行计算，彼此完全隔离。

#### Decode 输入：每请求一个 token

进入 Decode 阶段后，情况简单很多：**每个请求本轮都只输入 1 个 token**——也就是上一步刚采样出、尚未写入 KV Cache 的最新 token。

因为每个请求长度固定为 1，不再需要拼接变长片段，也不再需要 `cu_seqlens`：张量里的第 i 项直接对应批次中的第 i 个请求。

```python
input_ids.append(seq.last_token)
positions.append(len(seq) - 1)
context_lens.append(len(seq))
slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
```
{: .nv-snippet }

这四行代码对应开头的三个问题：

- **算什么**：`input_ids` 取最新 token，`positions` 取它对应的位置下标（总长度减 1）。
- **写到哪**：`slot_mapping` 用 `block_table` 的最后一项和块内偏移，算出新 KV 的写入槽号。
- **读什么**：`context_lens` 记下包含本轮 token 在内的总长度；`prepare_block_tables()` 则把各请求的 `block_table` 堆成二维矩阵，短行右侧用 -1 补齐。

<figure class="nv-scheduler" id="nv-decode" aria-label="Decode 批次中每个请求的末尾 token、位置、上下文长度、写入槽位和块表"></figure>

默认的第 11 步展示了四路同时 Decode 时的完整输入。右侧展开了 `slot_mapping` 的计算过程，下半部分是补齐后的 4 × 53 块表，深色格即本轮写入的末块。

切到第 21、22 步，还能看到前面抢占事件在张量层面的痕迹。A 的位置只加了 1，但用满 #8 后接过了 D 释放的 #82，`slot_mapping` 从 2,303（8 × 256 + 255）直接跳到了 20,992（82 × 256 + 0）。

#### Attention 执行

Prefill 和 Decode 两条路径准备好的数据，最后在每一层的 `Attention.forward()` 中汇合，执行同一个动作：**先写入本轮新 KV，再读取完整上下文做注意力计算**。

```python
store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
if context.is_prefill:
    if context.block_tables is not None:
        k, v = k_cache, v_cache
    o = flash_attn_varlen_func(
        q, k, v,
        max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
        max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
        softmax_scale=self.scale, causal=True, block_table=context.block_tables,
    )
else:
    o = flash_attn_with_kvcache(
        q.unsqueeze(1), k_cache, v_cache,
        cache_seqlens=context.context_lens, block_table=context.block_tables,
        softmax_scale=self.scale, causal=True,
    )
```
{: .nv-snippet }

前面准备的所有字段在这里使用：

- **写**：无论哪种模式，都先按 `slot_mapping` 把本轮新算出的 `k`、`v` 写入 `k_cache`、`v_cache`。
- **读**：Prefill 用 `flash_attn_varlen_func` 按 `cu_seqlens_q`、`cu_seqlens_k` 切分各请求，若本批存在前缀缓存（`block_tables` 非空），就直接从 `k_cache`、`v_cache` 按块表读回历史 KV。Decode 则用 `flash_attn_with_kvcache`，按 `block_tables` 和 `context_lens` 读出每个请求的全部上下文。

回到本节开头第 3 步的 B，整件事就完整了。进入注意力计算前，本轮的 226 个新 KV 已经通过 `slot_mapping` 写进了 #25；计算时，Attention 通过 `block_tables` 读回 #0～#1、#9～#25，再由因果掩码遮住当前位置之后的 token。

<figure class="nv-scheduler" id="nv-mask" aria-label="第 3 步 B 的因果注意力可见范围"></figure>

于是第一个 Query（位置 4,608）恰好看到 4,608 个历史位置和自己，共 4,609 个位置；最后一个 Query（位置 4,833）则看到全部 4,834 个位置——只算最后 226 个 token，却得到了与完整前向完全等价的结果。

## 2. Mini SGLang 调度逻辑

<script defer src="{{ '/assets/js/mini-sglang-scheduling.js' | relative_url }}"></script>

有了第 1 节对 Nano vLLM 调度逻辑的认知基础，再看 Mini SGLang 就无需重新构建"调度模型"。因为设计理念差异，很多组件换了一种组织形式，但本质功能不变。

### 2.1 概念与组件对照

| 职责 | Nano vLLM | Mini SGLang | 要点 |
| --- | --- | --- | --- |
| 调度循环 | LLMEngine.step() | Scheduler.normal_loop() | 选批 → 前向 → 后处理 |
| 请求 | Sequence | PendingReq / Req / ChunkedReq | Mini SGLang 用类型表达状态，不再维护显式状态枚举 |
| 队列管理 | Scheduler 内的 waiting / running 队列 | PrefillManager.pending_list + DecodeManager.running_reqs | 同样是 Prefill 优先于 Decode，但拆分了独立管理器，并由 PrefillAdder 调度请求 |
| KV 缓存与前缀复用 | BlockManager + 定长 Block 哈希表 | CacheManager + RadixPrefixCache | 从块哈希表演进为 Radix 前缀树 |
| 页表 | 每条请求自带 block_table | 全局 Token 级页表 page_table， TableManager 分配索引  | 从局部维护到全局索引 |
{: .nv-setup }

#### 一次推理循环

Mini SGLang 同步主循环的核心代码：

```python
def normal_loop(self) -> None:
    blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
    for msg in self.receive_msg(blocking=blocking):
        self._process_one_msg(msg)

    forward_input = self._schedule_next_batch()
    ongoing_data = None
    if forward_input is not None:
        ongoing_data = (forward_input, self._forward(forward_input))

    self._process_last_data(ongoing_data)
```
{: .nv-snippet }

主体与 Nano vLLM 的 `step()` 几乎完全相同：

- **`_schedule_next_batch()`** 对应 `scheduler.schedule()`：Prefill 优先；选出 `Batch` 后立即完成物理页分配与 Attention 元数据构造。
- **`_forward()`** 对应 `model_runner.call("run", ...)`：读取输入、执行模型前向并采样。
- **`_process_last_data()`** 对应 `scheduler.postprocess()`：等待采样结果拷回 CPU，判断是否结束，释放已完成请求或将新完成 Prefill 的前缀写入缓存。

#### 请求的生命周期

在 Nano vLLM 里，一条 `Sequence` 靠 `status` 在 `WAITING`、`RUNNING`、`FINISHED` 之间跳转。Mini SGLang 把它拆成了三个轻量对象，状态直接由**对象类型**决定：

- **排队中**：新请求以 `PendingReq` 停留在 `PrefillManager.pending_list`。
- **分块 Prefill 未完成**：`PrefillAdder` 产出 `ChunkedReq`
- **进入 Decode**：能在本轮调度中算完的 Prefill 产出普通 `Req`。
- **结束释放**：达到最大长度或命中 EOS 后，移出 `running_reqs`。

**Mini SGLang 不存在抢占逻辑**。它不在运行时把请求踢回等待队列，而是在准入阶段直接预留未来输出空间，属于一种比较保守的调度策略。

#### 请求的计算进度

对照 Nano vLLM 的 `Sequence`，Mini SGLang 的 `Req` 同样需要回答“算到了哪里”，但它额外记录了未来还要生成多少。

<figure class="nv-scheduler" id="ms-progress" aria-label="Nano vLLM 的 Sequence 与 Mini SGLang 的 Req 计算进度字段对照"></figure>

Decode 阶段，每执行完一轮前向，就把 `cached_len` 推进到 `device_len`，再把 `device_len` 加 1，为下一轮的单个 token 做好准备。Mini SGLang 把所有正在 Decode 请求的 `remain_len` 汇总，作为新请求进入时的预留空间。

### 2.2 调度实验设置

沿用第 1.2 节的四个 Mooncake 请求（A、B、C、D），保持总 KV 容量、单步 Prefill 预算与并发上限不变：

| 参数 | 取值 | 含义 |
| --- | ---: | --- |
| page_size | 1 | 按 token 粒度分配 KV 槽位 |
| num_pages | 21,248 | KV Cache 的物理槽总数（与 Nano vLLM 83 × 256 等价） |
| max_extend_tokens | 4,096 | 每轮 Prefill 的新计算 token 上限 |
| max_running_req | 16 | 允许同时活跃的最大请求数 |
{: .nv-setup .nv-params }

这里采用默认的 `page_size = 1`，以便直接观察 token 级页表与前缀树的行为。

### 2.3 调度演示

#### 整体调度逻辑

横轴选取了 434 轮调度中的关键步，两个队列同样从上往下读（从队首至队尾）。拖动滑块或点击播放，可以观察 `pending_list`、`running_reqs` 与本轮 batch 的推进过程。

<figure class="nv-scheduler" id="ms-paths" aria-label="Mini SGLang 在相同四个请求上的调度回放"></figure>

- **第 1 步，A、B 同批进入 Prefill。** A 用掉 2,290 个 token 的预算后，调度器把剩余的预算直接切给 B，以 `ChunkedReq` 拼入同一批次。
- **第 2 步，B 完成 Prefill 并去重。** B 算完剩下的 token 后进入 `running_reqs`。第 3 步 A、B 开始 Decode。
- **第 10 步，C 进入 `running_reqs`，D 被拦在队列中。** C 算完最后的 token 后进入 `running_reqs`。随后检查 D 时，由于已预留空间加上 D 的预估需求超过了当前可用容量，D 留在 `pending_list` 等待。
- **第 11～80 步，三路稳定 Decode。** A、B、C 持续推进，第 80 步 C 完成，占有的槽位解锁，转为可驱逐缓存。
- **第 81 步，驱逐 C 的叶子节点，D 完成 Prefill。** 可用容量骤增，D 完成 Prefill 进入 `running_reqs`，随后在第 434 步全部结束。

#### 请求准入判断与全局页表

切换下方四个关键时刻，可以观察全局 KV 槽的分布变化，以及 `PrefillAdder` 的请求准入判断。

<figure class="nv-scheduler" id="ms-admission" aria-label="Mini SGLang 在第 10、22、80、81 步的 KV 槽分布与准入核算"></figure>

#### Radix 压缩前缀树

Mini SGLang 用一棵 Radix 树组织已缓存前缀：共享部分自动分裂为公共父节点，正在使用的路径通过 `ref_count > 0` 锁定保护，空闲叶子节点（`ref_count == 0`）按访问时间戳按需驱逐。

<figure class="nv-scheduler" id="ms-radix" aria-label="Mini SGLang 的 Radix 前缀树在第 1、2、10、80、81 步的演进"></figure>

### 2.4 代码关联

这里通过代码来回答 2.3 节调度演示中出现的几个关键行为。

#### 分块 Prefill 与同批前缀去重

Mini SGLang 在单轮 Prefill 内尽可能吃满 `token_budget`，允许把剩余预算切给后续请求作为 `ChunkedReq`。

##### 第 1 步，B 为什么能直接拼进同一批次？

在 `PrefillAdder.try_add_one()` 中，只要剩余 `token_budget > 0` 且准入检查通过，`_add_one_req()` 就会按剩余预算切出一段并决定返回 `ChunkedReq` 还是普通 `Req`：

```python
remain_len = pending_req.input_len - cached_len
chunk_size = min(self.token_budget, remain_len)
is_chunked = chunk_size < remain_len
CLS = ChunkedReq if is_chunked else Req
self.token_budget -= chunk_size
self.reserved_size += remain_len + pending_req.output_len
```
{: .nv-snippet }

第 1 步 A 用掉 2,290 后，`token_budget` 还剩 1,806。循环继续检查队里的 B，准入通过后立即用这 1,806 构造 `ChunkedReq` 并拼入本轮批次，同时把 B 留在 `pending_list` 队首等待下一轮。

##### 第 2 步，B 入树时为什么还要做前缀去重？

第 1 步调度 B 时，A 未执行前向，token 还没写入 Radix 树，B 只能从 0 开始计算。等第 2 步 B 完成 Prefill，在 `_process_last_data()` 中调用 `cache_req(B, finished=False)` 入树时，发现前 512 个 token 已经在第 1 步被 A 写入。

```python
cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
self.unlock(old_handle)
if cached_len > old_handle.cached_len:
    self._free(page_indices[old_handle.cached_len : cached_len].clone())
...
if cached_len > old_handle.cached_len:
    matched_indices = new_handle.get_matched_indices()
    page_indices[old_handle.cached_len : cached_len].copy_(
        matched_indices[old_handle.cached_len : cached_len]
    )
```
{: .nv-snippet }

`CacheManager` 随即释放 B 重复分配的槽位，并把全局页表中 B 对应的部分改为 A 建好的共享槽位。

#### 请求准入

由于不存在运行时的抢占逻辑，Mini SGLang 把显存安全全部前置到了 Prefill 的准入阶段。每一条新请求入队前，都必须确保当前可用空间足以覆盖所有运行中请求与自身未来的最大输出。

##### 第 10 步，为什么拦下 D？

进入 `PrefillManager.schedule_next_batch()` 时，`PrefillAdder` 先从 `DecodeManager` 取得所有运行中请求未来的最大 Decode 需求，再在 `_try_allocate_one()` 里做准入校验。

```python
extend_len = req.input_len - cached_len
estimated_len = extend_len + req.output_len

if estimated_len + self.reserved_size > self.cache_manager.available_size:
    return None
self.cache_manager.lock(handle)
if estimated_len + self.reserved_size > self.cache_manager.available_size:
    return self.cache_manager.unlock(handle)
```
{: .nv-snippet }

第 10 步检查 D 时，已预留空间 1,294（含运行中的 A、B 剩余输出与本轮刚排入的 C）加上 D 的 `estimated_len`（1,500 + 354 = 1,854）合计 3,148，超过了当时可用的 2,340，第一次检查即返回 `None`，D 留在 `pending_list` 等待。

##### 为什么锁住前缀后还要做第二次容量校验？

上面代码里存在两次 `if` 判断。第一次检查通过后，调用 `lock(handle)` 会把命中路径上原本 `ref_count == 0` 的节点锁住，将其从 `evictable_size` 移入 `protected_size`，导致 `available_size` 随之下降。如果锁完之后剩余可用空间不再满足预算，就必须立即退回并拒绝本次准入。

#### Radix 前缀缓存与按需驱逐

Mini SGLang 用压缩前缀树管理已缓存前缀。

##### 第 80 步，C 完成后为什么没有立刻清空槽位？

请求结束时，`_free_req_resources()` 会调用 `cache_req(req, finished=True)` 将已计算的上下文写入前缀树。此时 C 的独占分支 `ref_count` 归零，但槽位并未立刻归还 `free_slots`，而是留在树上计入 `evictable_size`，以便后续可能到达的同前缀请求直接复用。

##### 第 81 步，D 分配空间时如何触发驱逐？

直到 `_prepare_batch()` 真正需要为本轮计算分配物理槽位时，`CacheManager._allocate()` 才会检查 `free_slots` 是否够用，不够则向 Radix 树发起驱逐请求。

```python
def _allocate(self, needed_pages: int) -> torch.Tensor:
    if needed_pages > (free_pages := len(self.free_slots)):
        evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
        self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
    allocated = self.free_slots[:needed_pages]
    self.free_slots = self.free_slots[needed_pages:]
    return allocated
```
{: .nv-snippet }

第 81 步 D 需要 1,500 个槽位，但 `free_slots` 只有 1,386，差 114 个。`_allocate()` 调用 `RadixPrefixCache.evict(114)`。因为 C 在共享 512 之后没有再分叉，其独占的 13,102 个槽位被压缩在同一个叶子节点内，弹出该节点后便一次性回收进了 `free_slots`。

### 2.5 从调度结果到模型输入

Mini SGLang 同样需要把调度出的 `Batch` 翻译成三组张量：

- **算什么**：直接送进模型的 `batch.input_ids` 和 `batch.positions`。
- **新 KV 写到哪**：本轮新计算 KV 的写入槽号 `batch.out_loc`（对应 Nano vLLM 的 `slot_mapping`）。
- **历史 KV 从哪读**：写入 `batch.attn_metadata` 的页表/索引（`page_table` / `indices`）以及有效长度（`cu_seqlens_q`、`cu_seqlens_k`、`cache_seqlens`）。

与 Nano vLLM 相比，三个问题完全对应，但组织方式发生了两方面变化：**用 GPU 常驻二维表替代每轮 CPU 拼接**，以及**将 Prefill 和 Decode 合并为同一套输入准备路径**。

#### GPU 常驻的 `page_table` 与 `token_pool`

Mini SGLang 在初始化时在 GPU 上预分配两张形状相同的二维表：`page_table` 和 `token_pool`，大小均为 `[max_running_req + 1, aligned_max_seq_len]`。

每条活跃请求在准入时获得一个固定行号 `table_idx`：

- `token_pool[table_idx, pos]` 存放该请求在位置 `pos` 上的 token id；
- `page_table[table_idx, pos]` 直接存放该位置对应的一维 KV 物理槽号。

即便配置 `page_size > 1`，全局 `page_table` 内部也始终按 `page_size = 1` 展开存储每个位置的物理槽号。

此外，物理槽位改为**按步增量分配**。进入 `_prepare_batch()` 时，只为本轮 `[cached_len, device_len)` 跨越的新页申请槽位并写入 `page_table`。

#### 统一输入准备

Nano vLLM 将输入准备拆成 `prepare_prefill()` 和 `prepare_decode()` 两条路径；Mini SGLang 则把两者统一到 `Scheduler._prepare_batch()` 与 `_forward()` 中，Decode 只是 `extend_len == 1` 的特例。

```python
# Scheduler._prepare_batch()
self.engine.graph_runner.pad_batch(batch)
self.cache_manager.allocate_paged(batch.reqs)
batch.positions = _make_positions(batch, self.device)
input_mapping = _make_input_tuple(batch, self.device)
write_mapping = _make_write_tuple(batch, self.device)
batch.out_loc = self.engine.page_table[input_mapping]
self.engine.attn_backend.prepare_metadata(batch)

# Scheduler._forward()
batch.input_ids = self.token_pool[input_mapping]
forward_output = self.engine.forward_batch(batch, sample_args)
self.token_pool[output_mapping] = forward_output.next_tokens_gpu
```
{: .nv-snippet }

对照开头的三个问题，这几行代码的职责很清晰：

- **算什么**：用 `(table_idx, positions)` 拼出二维索引 `input_mapping`，直接从 `token_pool[input_mapping]` 取出 `input_ids`；采样出的新 token 再按 `write_mapping` 写回 `token_pool`，供下一轮直接使用。
- **新 KV 写到哪**：用同一组 `input_mapping` 查 `page_table`，直接得到写入槽号 `batch.out_loc`。
- **历史 KV 从哪读**：交给 `attn_backend.prepare_metadata()`，按各请求的 `extend_len` 与 `device_len` 从 `page_table` 中整理历史索引与累计长度（`cu_seqlens_q`、`cu_seqlens_v`、`cache_seqlens`）。

<figure class="nv-scheduler" id="ms-inputs" aria-label="Mini SGLang 通过二维坐标 input_mapping 同时索引 token_pool 与 page_table，并在采样后写回 token_pool"></figure>

#### Attention 执行

准备好的张量与元数据最终在每一层的 Attention 后端中汇合。以 `FlashAttentionBackend.forward()` 为例，核心动作与 Nano vLLM 完全一致——**先写本轮新 KV，再读完整上下文做注意力计算**：

```python
self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
return _fa_sgl_impl(
    q=q,
    k_cache=self.kvcache.k_cache(layer_id),
    v_cache=self.kvcache.v_cache(layer_id),
    page_table=metadata.page_table,
    cache_seqlens=metadata.cache_seqlens,
    cu_seqlens_q=metadata.cu_seqlens_q,
    cu_seqlens_k=metadata.cu_seqlens_k,
    max_seqlen_q=metadata.max_seqlen_q,
    softmax_scale=self.scale,
    version=self.version,
)
```
{: .nv-snippet }

- **写**：无论 Prefill 还是 Decode，都先按 `batch.out_loc` 把本轮新算出的 `k`、`v` 写入当前层的 `kv_cache`。
- **读**：再通过 `metadata` 中的页表与累计长度读回每条请求的完整历史 KV，完成因果注意力计算。

## 总结

以上就是两个推理引擎的调度逻辑，最开始读的时候，可能觉得非常复杂繁琐，但仔细研究过后，会发现概念上有很多相通之处，只是设计理念有所不同。本文仅停留在机制拆解层面，至于这些设计取舍在真实硬件和不同负载下会带来怎样的性能差异，将留到下篇通过实验进一步对比验证。
