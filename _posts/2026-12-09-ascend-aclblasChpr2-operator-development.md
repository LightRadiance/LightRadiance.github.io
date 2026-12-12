---
layout: post
title: "Ascend aclblasChpr2 Operator Development"
date: 2026-12-09
description: 昇腾社区任务，一次 aclblasChpr2 算子开发经历
tags: [AI Infra, 昇腾]
---

笔者参加了昇腾社区的"11月社区任务-aclblasChpr2算子开发(A2A3)"活动，借此文简单讲述一下算子实现思路以及验证部分。

## aclblasChpr2 算子定义

aclblasChpr2 是 BLAS Level-2 中的**单精度复数 Hermitian 压缩存储秩-2 更新（Hermitian Packed Rank-2 Update）**算子，目标硬件为 Atlas 800T A2/A3，功能语义对标 cuBLAS 的 cublasChpr2，数值参考 Netlib CBLAS cblas_chpr2。

### 数学定义与接口签名

给定复数标量 $\alpha \in \mathbb{C}$、长度为 $n$ 的复数向量 $x, y \in \mathbb{C}^n$ 以及 $n \times n$ 的 Hermitian 矩阵 $A$（满足 $A = A^H$），算子原地更新矩阵 $A$：

$$
A \leftarrow \alpha \, x y^H + \bar{\alpha} \, y x^H + A
$$

其中 $\bar{\alpha}$ 表示 $\alpha$ 的复共轭，$x^H, y^H$ 表示共轭转置。由于结果依然是 Hermitian 矩阵，**主对角线元素的虚部在更新后强制置零**（$A_{ii} \in \mathbb{R}$）。

在 ops-blas 工程中，公共接口声明如下：

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy,
    aclblasComplex* ap);
```

主要参数及约束如下表所示：

| 参数 | 类型 | 含义与约束 |
| --- | --- | --- |
| handle | aclblasHandle_t | ops-blas 句柄，绑定执行 stream，非空 |
| uplo | aclblasFillMode_t | 指定读写上三角（ACLBLAS_UPPER）或下三角（ACLBLAS_LOWER） |
| n | int | 矩阵阶数，$n \ge 0$；$n = 0$ 时完成前置校验后直接成功返回 |
| alpha | const aclblasComplex* | complex64 标量指针，**同时支持 Host 和 Device 指针** |
| x, y | const aclblasComplex* | 输入向量，逻辑长度 $n$，物理元素数至少为 $1 + (n - 1) \cdot \lvert \text{inc} \rvert$ |
| incx, incy | int | 步长，非零且不得为 INT_MIN；支持负步长 |
| ap | aclblasComplex* | 原地更新的压缩矩阵，共 $n(n+1)/2$ 个 complex64 元素 |

### 压缩存储布局

与常规二维矩阵不同，Hermitian 矩阵上下三角互为共轭，因此 aclblasChpr2 采用 **Netlib BLAS 列主序压缩存储（Packed Column-Major）**约定：只将 uplo 指定的上三角或下三角逐列无间隙地展开到一维数组 ap 中。

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_packed_layout.png' | relative_url }}" alt="Hermitian 压缩存储布局示意" loading="lazy">
  <figcaption>图 1　Hermitian 压缩存储的上三角与下三角展开方式</figcaption>
</figure>

元素 $A(i, j)$ 在一维数组 ap 中的复数下标为：

- **UPPER**（$0 \le i \le j < n$）：$\text{idx}(i, j) = i + \frac{j(j+1)}{2}$
- **LOWER**（$0 \le j \le i < n$）：$\text{idx}(i, j) = i + \frac{j(2n - j - 1)}{2}$

---

## 核心问题及实现思路

在昇腾 arch22 架构上使用 Ascend C 开发 AIV 向量算子，与 CUDA 的 SIMT 线程模型有本质差异：NPU 只有几十个粗粒度 AIV 核，片上 Unified Buffer（UB）容量有限且需要显式 DMA（MTE2/MTE3）搬运，同时向量指令与片上缓存都有严格的字节对齐约束。

整个算子设计主要围绕两个核心问题：**多核如何切分与均衡** 与 **单核如何完成计算**，除此以外还要考虑**流水线同步与对角线特殊处理**等细节问题。

### 多核如何切分与均衡？

首先看硬件架构约束：

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/npu_arch22.png' | relative_url }}" alt="Ascend NPU2201 (arch22) 硬件架构图" loading="lazy">
  <figcaption>图 2　Ascend 910B（arch22 / dav-2201）AIC 与 AIV 硬件架构图</figcaption>
</figure>

我们在多核切分 ap 时，选择以 **64 字节（8 个 complex64）**作为跨核边界的对齐粒度，主要基于两方面硬件考量：

1. **DMA 搬运效率**：MTE2/MTE3 擅长大块连续搬运，普通 DMA 的最小对齐粒度为 32 字节。
2. **Scalar D-Cache 缓存行一致性**：从图 2 可以看到，每个 AIV 核内部的 Scalar 单元访存走独立的 DCache 路径，缓存行大小为 **64 字节**，且**不同核的 Cache 之间没有硬件一致性**。如果两个核的写入区间落在同一个 64 字节缓存行内，就会发生静默覆盖。

> **指针非 8 字节对齐的保护**：由于单个 complex64 占 8 字节，如果调用方传入的 ap 首地址无法被 8 整除（例如仅 4 字节对齐），那么物理 64 字节边界会恰好劈开某个复数的实部和虚部。遇到这种情况，Host 侧直接令 numBlocks = 1 退化为单核执行，优先保证正确性。

当 ap 满足 8 字节对齐时，起始物理地址未必恰好落在 64 字节边界上，因此 Host 侧先算出首地址前方的虚拟占位格数 apPadding（$0 \sim 7$ 个复数），确保所有跨核切点都严格对齐到真实 GM 物理地址的 64 字节边界。

接下来，如何给每个核分配区间？由于压缩三角矩阵每列长度从 $1$ 线性变化到 $n$，单纯按元素均分在 $n$ 较大时会导致严重倾斜——短列端的一个核要跨越几十上百列（触发大量列段 DMA 启动与同步开销），而长列端的核只处理寥寥几列。因此划分采用**两档策略**：

- **$n \le 64$（按 64B 对齐单元等分）**：矩阵规模很小，直接把含 apPadding 在内的 64B 单元数均分给各核，单元数余数依次分给前几个核。

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_equal_split.png' | relative_url }}" alt="n <= 64 带 apPadding 的 64B 对齐等分示意" loading="lazy">
  <figcaption>图 3　n ≤ 64 场景下带 apPadding = 3 的 64B 物理边界等分示意</figcaption>
</figure>

- **$n > 64$（加权工作量二分切分）**：为每一列建立代价估算函数 Chpr2WorkBeforeCol，综合三部分开销：
  - 单个复数元素计算开销：权重 $1$；
  - 每个列段的固定启动开销（DMA + 同步）：权重 2 * TILE_ROWS（$2048$）；
  - 跨行块时列系数 x[j], y[j] 不在当前 UB 行块内、需额外读 GM 标量的开销：权重 TILE_ROWS / 2（$512$）。

总工作量均分到各核后，用二分法定位理论切分列并在列内线性插值得到理论下标，最后**四舍五入吸附到最近的 64 字节物理边界**，这里以 n = 8 作为示例。

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_workload_split.png' | relative_url }}" alt="n > 64 加权工作量划分与 64B 边界吸附示意" loading="lazy">
  <figcaption>图 4　加权工作量二分切分与 64B 物理边界吸附</figcaption>
</figure>

---

### 单核如何完成计算？

每个核拿到自己独占的连续 packed 区间 [begin, end) 后，先用二分法反推出涉及的首尾列 [firstCol, lastCol]，进而确定行范围 [rowBegin, rowEnd)。

#### 外层行块 + 内层列段交集

为了复用片上 UB 中的 x、y 向量，避免每处理一列就重复从 GM 搬运整条向量，Kernel 采用**外层按行分块（TILE_ROWS = 1024）、内层按列遍历**的结构：

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_tile_loop.png' | relative_url }}" alt="外层行块与内层列段交集遍历示意" loading="lazy">
  <figcaption>图 5　外层 1024 行块复用与内层列段三者交集计算流程</figcaption>
</figure>

每个行块循环依次完成：

1. **行块加载与预缩放**：将当前最多 1024 行的 x、y 搬入 UB，先保留原始 xRaw/yRaw（供后续同一行块内的列系数直接读取），再预先乘以 $\alpha$ 和 $\bar{\alpha}$ 得到 xScaled、yScaled 及其旋转版本 sprime。
   > **为什么把 $\alpha$ 先乘在行上，而不是折叠到列系数上？** 这与 cuBLAS 的计算结合律 $(\alpha x_i)\bar{y}_j$ 保持严格一致。当输入包含 Inf、NaN 或极大数时，且保留 $\alpha$ 零分量参与乘法（0 * Inf = NaN），行先缩放能够天然保证非有限值传播行为与金标完全吻合。
2. **内层列段更新**：遍历当前行块有交集的列 $j$，对「三角列范围」「当前行块」「本核 packed 区间」三者求交集得到本次实际要更新的连续列段 [packedLo, packedHi)。读取列系数 x[j], y[j] 时，若 $j$ 落在当前行块内就直接读 UB，否则从 GM 标量加载。

#### 复数乘法的 SIMD 向量化展开与三大索引表

在列 $j$ 的更新循环中，列系数 $t_1 = \bar{y}_j$、$t_2 = \bar{x}_j$ 是固定的复数标量 $c + di$。将单个复数乘法展开：

$$
(a + bi)(c + di) = (ac - bd) + (bc + ad)i = (a, b) \cdot c + (-b, a) \cdot d
$$

把整段列向量按实虚交错展开为两条等长 float 向量：
- $R_1 = (a_0, b_0, a_1, b_1, \dots)$（即 xScaled / yScaled）
- $R_2 = (-b_0, a_0, -b_1, a_1, \dots)$（即旋转布局 sprime）

这样整段复数标量乘法就退化成了**两条连续的 SIMD 向量指令**：`Muls(out, R1, c)` + `Axpy(out, R2, d)`。

为了在 UB 中高效构造 $R_2$ 并处理列段起点不满足 32 字节对齐的情况，Kernel 在进入主循环前预先生成三张索引表：

- **splitIdx**：[0, 8, 16, ...]，配合两次 Gather 将交错的实部与虚部分别提取到 ubWork 的前半段（偏移 0）和后半段（偏移 4096）。
- **packIdx**：[4096, 0, 4100, 4, 4104, 8, ...]，再经一次 Gather 直接拼出旋转布局 $R_2$。
- **shiftIdx**：[0, 4, 8, 12, ...] 连续 float 字节偏移。由于 Vector 指令要求源地址必须 **32 字节（4 个复数）对齐**，当列段局部行起点 localRow 不对齐时，我们先向前退回最近的 32B 边界，多算 h 个复数，再用 Gather 配合 shiftIdx 从偏移处精确截出有效列段。

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_complex_simd.png' | relative_url }}" alt="复数乘法 SIMD 向量化展开与非 32B 对齐处理示意" loading="lazy">
  <figcaption>图 6　旋转布局 sprime 构造（上）与列段非 32B 对齐的向前补齐截断（下）</figcaption>
</figure>

#### 非单位步长搬运与负步长约定

标准 BLAS 约定中，无论 inc 正负，指针 vec 始终指向物理数组的**最低地址**。当 inc < 0 时逻辑下标按逆序映射，例如 n = 3, inc = -2 时物理数组 [P0, _, P2, _, P4] 对应的逻辑元素为 x[0] = P4, x[1] = P2, x[2] = P0，统一公式为：

$$
\text{physIdx}(k) = \begin{cases} k \cdot \text{inc}, & \text{inc} > 0 \\ (n - 1 - k) \cdot \lvert \text{inc} \rvert, & \text{inc} < 0 \end{cases}
$$

针对不同步长跨度，实现了**三级搬运策略**（见图 7）：
- **小步长（$\lvert \text{inc} \rvert \le 16$）**： 将连续物理跨度合并为大块连续 DataCopyPad 一次读入 UB，再在 UB 中动态计算偏移并用 Gather 抽取，消除细碎 8B DMA 的高频启动开销。
- **中大步长（$\lvert \text{inc} \rvert > 16$ 且间隔 $\le 4\text{ GiB}$）**：直接使用 DataCopyPad 跨步搬运；由于硬件规定每块搬入 UB 后自动 32B 对齐（8B 有效 + 24B 占位），随后用 Gather 按 32B 步距紧凑抽取到 ubRaw。
- **极端超大步长（间隔 $> \text{UINT32\_MAX}$）**：超出 DataCopyPad 的 32 位 stride 表示范围，自动降级为 64 位物理下标逐元素 LoadScalar 读入。

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_strided_load.png' | relative_url }}" alt="非单位步长三级搬运策略与负步长映射示意" loading="lazy">
  <figcaption>图 7　BLAS 负步长逆序映射与非单位步长的三级 DMA/Gather 搬运策略</figcaption>
</figure>

#### 小矩阵专用快路径与 UB 预算

当 $n \le 2$、单位步长且为 Host alpha 时，通用路径的索引表构造与多块缓冲区初始化反而成了主导开销。因此专门增加了一条单核标量快路径：仅申请 3 块 32B UB（共 96B），一次 DataCopyPad 搬完 x、y、ap，标量算完后一次写回。

通用路径按 **TILE_ROWS = 1024** 分配的单核 UB 预算如下，完全落在 192 KiB 硬件上限内：

| UB 缓冲区 | 用途 | 单核占用 |
| --- | --- | ---: |
| x/y raw、scaled、sprime | 原始向量与缩放后的正/旋转两种布局 | 48 KiB |
| AP、D1、D2、work | 列段 AP、两项外积结果及临时工作区 | 32 KiB |
| shiftIdx、packIdx、splitIdx | 三张 Gather 索引表 | 20 KiB |
| scalar | Device alpha 与列系数标量读取 | 32 B |
| strided（仅非单位步长分配） | 跨步 DMA 暂存区 | 32 KiB |
| **合计（单位步长 / 含跨步）** | — | **100 KiB / 132 KiB** |

---

### 流水线同步与对角线特殊处理

Ascend AIV 内部 MTE2、Vector、Scalar、MTE3 四条流水线是异步并发执行的，必须通过 HardEvent 精确维护数据依赖。核心更新函数的同步时序如下：

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_pipeline_sync.png' | relative_url }}" alt="UpdatePackedColumnSegment 异步流水线与 HardEvent 同步时序图" loading="lazy">
  <figcaption>图 8　列段更新中 MTE2 / Vector / Scalar / MTE3 四条流水线的并发与事件同步链</figcaption>
</figure>

- **计算与搬入重叠**：发出 DataCopyPad 读入旧 AP 后不立即等待，而是并发在 Vector 流水线上执行两次 ComputeInterleavedMul 算出 ubD1 和 ubD2，掩盖一部分 GM 读取延迟。
- **非对角段路径（图 8 红线）**：经 MTE2_V 确认 ubAP 就绪后，做两次 Add 累加，再经 V_MTE3 写回 GM。
- **含对角段路径（图 8 蓝线）**：对角元素的虚部必须强制清零，且实部应与标量精度口径一致。因此先经 MTE2_S 由 Scalar 读出旧对角实部 oldReal，经 S_V 放行向量加法；向量写完后再经 V_S 由 Scalar 用同一份缩放行元素算出精确的实部增量 dRe，覆写对角实部为 oldReal + dRe、虚部置 0.0f，最后经 S_MTE3 写回 GM。
- **段间与块间收束**：每段写回后经 MTE3_S 等待完成再进入下一列段；切换 1024 行块和退出 Kernel 时使用 `PipeBarrier<PIPE_ALL>()` 全局收束。

---

## 验证

### 环境构建与参考库准备

本次正式性能验证环境为 **Atlas 800T A2（Ascend 910B3）+ CANN 9.1.0**，精度参考库使用 **Netlib LAPACK/CBLAS 3.10.0**。构建与编译步骤如下：

```bash
# 1. 安装 Fortran 编译器用于编译 Netlib 参考库
sudo apt-get install -y gfortran

# 2. 下载并准备 Netlib LAPACK 3.10.0 参考库
mkdir -p /home/downloads/chpr2
curl -fL \
  https://codeload.github.com/Reference-LAPACK/lapack/tar.gz/refs/tags/v3.10.0 \
  -o /home/downloads/chpr2/lapack-3.10.0.tar.gz

python3 test/symv/chemv/prepare_netlib.py \
  --archive /home/downloads/chpr2/lapack-3.10.0.tar.gz \
  --work-dir "$PWD/output/chpr2-netlib"
export CHPR2_NETLIB_CONFIG="$PWD/output/chpr2-netlib/netlib-reference.cmake"

# 3. 编译 arch22 算子与 ATK/GTest 测试程序
bash build.sh --ops=chpr2 --soc=ascend910b3
```

### 分组自验证命令

通过自验脚本 `task_submission/verify_chpr2.py` 依次执行边界接口、全量精度、特殊值以及正式性能测试：

```bash
runner=task_submission/verify_chpr2.py

# 边界接口测试（核心：校验顺序、quick return、Device alpha、stream 顺序、混合非有限值）
python3 "$runner" boundary --device 0

# 全量精度测试（核心：1000 条 CSV 用例）与官方 GPU 特殊值补测（6 条）
python3 "$runner" accuracy --device 0
python3 "$runner" special --device 0

# 全量正式性能测试（核心：200 条用例）
python3 "$runner" kernel --device 0
```

### 验收结果汇总

所有分组测试均 100% 通过：

| 测试分组 | 通过数 | 核心验收标准与实测结果 |
| --- | ---: | --- |
| 常规精度 | **1000 / 1000** | 对标 Netlib CBLAS 3.10.0（$\text{atol} = \text{rtol} = 2^{-13}$），878 条数值比对实部/虚部匹配率均 100% |
| GPU 特殊值 | **6 / 6** | 含 Inf / NaN 与非零对角虚部，24,642 个分量全部匹配官方 cuBLAS 金标 |
| 边界接口 | **35 / 35** | 覆盖参数校验顺序、$n = 0$ 与 $\alpha = 0$ quick return、Device alpha 与 stream 顺序 |
| 正式性能 | **200 / 200** | msprof kernel-only 耗时，GPU/NPU 比值要求 $\ge 0.80\times$，实测中位数 **2.14×**、均值 **2.22×** |

下图为精度用例 TC_SQ_030 的实部与虚部比对日志，全部 130,816 个分量最大绝对误差为 0.0000e+00：

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/tc_sq_030_real.png' | relative_url }}" alt="TC_SQ_030 实部精度验证通过日志" loading="lazy">
  <figcaption>图 9　精度用例 TC_SQ_030 实部比对结果（0/130816 failures）</figcaption>
</figure>

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/tc_sq_030_imag.png' | relative_url }}" alt="TC_SQ_030 虚部精度验证通过日志" loading="lazy">
  <figcaption>图 10　精度用例 TC_SQ_030 虚部比对结果（0/130816 failures）</figcaption>
</figure>

200 条正式性能用例的 GPU/NPU 加速比分布（最低 0.84×，中位数 2.14×，最高 3.71×）以及关键瓶颈用例的优化前后对比如下：

<figure>
  <img src="{{ '/assets/images/ascend-aclblasChpr2-operator-development/chpr2_perf_distribution.png' | relative_url }}" alt="200 条性能用例加速比分布与典型瓶颈用例优化前后对比" loading="lazy">
  <figcaption>图 11　200 条正式性能用例 GPU/NPU 加速比分布（左）及 6 条瓶颈用例优化前后耗时对比（右）</figcaption>
</figure>

### 开发与调试中的关键 Issue

在从「跑通」到「全量达标」的过程中，主要定位并解决了三类问题：

1. **跨步长用例性能瓶颈（TC_PF_1005 / 1006 / 1088 / 1174）**
   - **现象**：初版对所有非单位步长都统一走 DataCopyPad 跨步搬运（每 8B 有效元素拆成一个独立 DMA 项），导致 4 条小步长（incx = 2, -2, 8, 16）用例全部超时，例如 TC_PF_1005（$n=512, \text{incx}=2$）高达 124.65 us，远超 25.99 us 上限。
   - **解决**：新增 LoadDenseStridedTile，对 $\lvert \text{inc} \rvert \le 16$ 将多元素物理跨度合并为单次连续大块 DMA 读入 UB，再用 Gather 一步抽取并处理负步长。优化后 TC_PF_1005 降至 **18.55 us**（提速 **6.7×**），TC_PF_1174 从 322.47 us 降至 **60.86 us**（提速 **5.3×**），4 条用例全部反超 GPU 基线。

2. **小 n 用例性能瓶颈（TC_PF_1008 / 1009）**
   - **现象**：$n = 1, 2$ 时通用路径的耗时卡在 7.00 us / 6.91 us，略高于 6.32 us / 6.62 us 的达标线。剖析原因，实际计算只有 1~3 个复数，耗时几乎全花在建索引表和初始化多块 UB 上。
   - **解决**：在 Host 与 Kernel 两侧同时识别 $n \le 2$ 单位步长 Host alpha 场景，直走单核 96B 标量快路径 Chpr2SmallUnitStride。优化后耗时降至 **2.64 us** 与 **3.36 us**，提速超 **2×**。

3. **偶然精度缺陷与特殊值不一致问题**
   - **现象**：开发早期曾遇到少量元素偶发出错，以及验收反馈中含 Inf/NaN 的特殊值用例（MST_31、MST_32）个别分量与 cuBLAS 金标不一致。
   - **根因与解决**：偶发出错源于异步流水线中 ubWork 在前一次 Gather 尚未结束时被复用、以及对角线 Scalar 读写与 Vector 累加之间缺少事件屏障，通过补齐 `PipeBarrier<PIPE_V>()` 与 MTE2_S → S_V → V_S → S_MTE3 同步链解决；特殊值差异则源于复数乘法结合顺序与零分量短路，改为「行先乘 alpha、不跳过零分量」并配合 volatile 阻止标量 FMA 融合后，与 cuBLAS 金标 100% 一致。

---

## 总结与碎碎念

完整参与了一次开发、验证、改进的流程，对算子开发有进一步的认识。虽然由于时间问题，没有成为第一个验收通过的，但还是收益颇多。

算子开发属于有明确目标的一类编程任务，存在精准的验收指标。AI 非常擅长解决这类任务，它可以根据测试结果快速迭代，这也是为什么社区任务在发布一两小时内就有人完成。估计任务发布伊始，这就不可避免的成为一场 AI 的角逐。这次开发任务我也完全依赖 AI，包括任务要求阅读、代码书写测试、材料验收整理整个流程(哈哈，除了 NPU 是我申请的)，只是事后对代码进行了学习整理。

**值得思考的是，在完全由 AI 主导的这样一个任务中，除了算子本身的设计，我们还能学到什么？**

第一点或许是验收标准的设计。我们应该思考什么样的验收标准能促使 AI 更好的完成任务？因此当以后接手一个反馈明确且全链路在计算机上的任务时，最需要下功夫的地方应该在于验收标准的设计，然后便可以快速的借助 AI 进行迭代。

第二点在于代码质量。我后续查看了最终 PR 的 aclblasChpr2 算子设计代码，kernel 文件长达 1300 行，是我代码量的两倍,同时代码中的分支逻辑相当复杂冗余，有很多特化路径。我不禁想要质问，这真的是一份好的代码吗？不过也是无可奈何，如果以后的代码都不再是人来审查，那代码量少与易读性好又有多大益处呢？无非是告诉 AI，“帮我压缩一下这段代码/帮我解释一下这段代码” 的时间罢了。