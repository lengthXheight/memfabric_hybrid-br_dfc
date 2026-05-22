# dispatch_ffn_combine 完整内核追踪

> 基于 perf-v2 (`e634518d` + ZBAL_PROF)，EP=4 为例

## 硬件模型

```
72 个物理 core:
  AIC (Cube):   block 0-23 × subblock 0     = 24 个 (每个含一个矩阵乘累加器)
  AIV (Vec):    block 0-23 × subblock 0,1    = 48 个 (每个含 Vector 单元 + MTE DMA)

AIC 标识: coreIdx = GetBlockIdx() 0..23
          coreNum = GetBlockNum() = 24
AIV 标识: coreIdx = get_block_idx() + get_subblockid() * get_block_num()
                    = 0..23 + (0或1)*24 = 0..47
          coreNum = get_block_num() * GetSubBlockNum() = 24 * 2 = 48
```

## 总入口 `operator()` — 硬件线程分流

```cpp
// operator():
AIC (24个) → GMM1(params)
             CrossCoreWaitFlag<0x2>(SYNCFLAGV2C)  // 等 SwiGLU 通知
             GMM2(params)
             return

AIV (48个) → DispatchAndCombine(params)
```

**此时 AIC**: 24 个 core 进入 `GMM1`，但第一个指令是 `CrossCoreWaitFlag<0x2>(syncgmmIdx=0)`——需要等 AIV 发 dispatch 完成信号。

---

## AIV 主流程: `DispatchAndCombine()`

### Step 1: `initZbalContext` — 所有 48 core

```
读 epMetaGM → 填充 epZbalContext_:
  comm, dataWindowBase, stateWindowBase, myRankId, worldSize, localDeviceMemSize

调 ZbalContextCommitAddrs():
  预计算 adjustedDataBase = dataWindowBase - myWorldRank * localDeviceMemSize
  预计算 adjustedStateBase = stateWindowBase - myWorldRank * localDeviceMemSize
  (让后续 GetZbalStateAddr/GetZbalDataAddr 远程调用省 1 次 GM 读)

设 tokenPerExpert layout: EP × (EP × expertPerRank padded to 128) 的 3D layout
算 metaSlotSize_: AlignUp((totalExperts + 3) * 4, 32)  // counts + GVA + flag + pad
```

### Step 2: Flag Toggle + Zero — core 0 + core 1 分工

```
core 0:
  读 PubFlag (DFC_STATE_PUB_FLAG_OFFSET)
  翻转: 1→2 或 2→1 (首次 0→2)
  ZbalStateFlagSet 写入 PubFlag
  设置 crossRankFlagValue_

core 1:
  清零本地 token counts (DFC_STATE_TOKEN_COUNTS_OFFSET)
  V pipe Duplicate + MTE3 DataCopy → 数据在 exchange window 里准备好
  供后续 moe AtomicAdd 使用

core 2-47: 什么都不做

→ 无 SyncAll — 多数 core 在 PublishMetaSlice 之前不需要 crossRankFlagValue_
  moe 的 SyncAll 保证 core 0 的 flag 写入全局可见
```

### Step 3: `moe_init_routing_quant_v2` — 所有 48 core 参与

AscendC 自动并行的算子。伪代码:

```
对每个 token:
  1. 查其 topK 个 expert_id
  2. 按 (expert_id, token_id) 排序
  3. 对输入 x 做 per-token 动态量化 (bf16 → int8)
  4. 量化后的 token 写入 ptrMoeExpandedX (local MOE workspace)
  5. AtomicAdd 当前 rank 的 expert token counts (localTokenPerExpert)
```

**输出**:
- `workspaceInfo.ptrMoeExpandedX` — 按 expert 排列的量化 token 数据
- `localTokenPerExpert` — 每个 expert 有多少 token
- `workspaceInfo.expandedRowIdx` — 排列索引 (row_id → (expert_id, position))
- `workspaceInfo.ptrMoePerTokenScale` — 每个 token 的 dequant scale

完成后 `SyncAll<true>()`。

→ **所有 48 core 读 PubFlag**, 统一 `crossRankFlagValue_` (其他 core 此时才读到 core 0 翻转后的值)

**此时 AIC**: 仍在第一个 `CrossCoreWaitFlag` 等信号。

### Step 4: `PublishMetaSlice` — 推送到远端 state window

```
所有 48 core 进入函数，但仅 EP 个 core 做实际工作:

分区: EP 个 remote rank 分配给 48 个 core
  EP=4: core 0→rank 0, core 1→rank 1, core 2→rank 2, core 3→rank 3
  core 4-47: startRank >= EP → 直接 return (大部分 core 空转)

活跃 core (0..EP-1):
  1. 构造 32B GVA slot: [GVA_lo(32b)|GVA_hi(32b)|flag(32b)|padding(224b)]
     flag = crossRankFlagValue_ (1或2)
  2. 从本地 exchange window 读自己的 token counts (DCCI + MTE2) → cntUb

  对每个分配的 remote rank r:
    DataCopy: GVA+flag slot → GetZbalStateAddr(r, DFC_STATE_DISPATCH_GVA_OFFSET + selfRank*32)
    DataCopy: token counts → GetZbalStateAddr(r, cntsBase + selfRank*cntBytes)
```

远端 rank 的 state window 被填充我们 rank 的 GVA+counts。

### Step 5: `CrossRankSync` — 从本地 state window 读回元数据

每个 rank 的 PublishMetaSlice 已经把 GVA+counts 推到了所有 rank 的 state window。
现在从自己的 state window 读回来:

```
for each dstEpIdx = coreIdx; dstEpIdx < EP; dstEpIdx += 48:

  ① GVA flag 等待 (仅 dstEpIdx != self): [P0-1 VECIN 优化]
     do {
       VECIN DataCopy 32B GVA slot (bypass L2, 无需 DCCI)
       SPIN_WAIT_CYCLES()  // 25 cycle sleep
     } while (slot[2] != crossRankFlagValue_)  // 远端还没推送完就一直等
     提取 GVA_lo/GVA_hi → remoteMoeGva_[dstEpIdx]

  ② 读 counts (DCCI per cache line + MTE2 DataCopy)
     从 cntsBase + dstEpIdx * totalExperts * 4 处读取
     → 写入 tmpBuffer (UB)

  ③ 写入 tokenPerExpert workspace (GM)

  ④ 计算 prevSum (prefix sum of token counts before current rank)

→ SyncAll<true>(): 所有 core 到齐

⑤ GVA 批量读:
     DCCI per cache line + 一次 MTE2 DataCopy
     读取所有 EP 个 GVA slot → 提取所有 rank 的 remoteMoeGva_[0..EP-1]
```

**典型分布 (EP=4, rank=0)**:
```
core 0, dstEpIdx=0 (self): 跳过 poll → 读 self counts (DCCI) → 写 tokenPerExpert[0]
core 1, dstEpIdx=1: VECIN poll slot[2] → 读 rank1 counts → 写 tokenPerExpert[1]
core 2, dstEpIdx=2: ...
core 3, dstEpIdx=3: ...
core 4-47: 没有 dstEpIdx, stride loop 不进
→ SyncAll
→ GVA 批量读: 所有 core 一起读 4 个 slot → remoteMoeGva_[0..3]
```

**输出**:
- `remoteMoeGva_[0..EP-1]` — 每个远端 rank 的 MOE workspace GVA
- `tokenPerExpert` — 所有 rank 的 per-expert token 数量
- `preSumBeforeRank` — 每个 rank 在每个 expert group 前的累计 token 偏移
- `cumsumMM` (仅 core 0) — prefix sum 表

### Step 6: 计算 `remoteCombineGva_[]` — 所有 48 core

```cpp
combOff = maxOutputSize * (K + ALIGN_512 + sizeof(float))

for each rank r:
  remoteCombineGva_[r] = remoteMoeGva_[r] + combOff
```

MOE workspace 布局 (每个 rank 相同):
```
[expanded tokens (maxOutputSize * (K+512) bytes)]
[per-token scales   (maxOutputSize * sizeof(float) bytes)]
[combine output     (maxOutputSize * n2 * sizeof(ElementD2) bytes)]   ← remoteCombineGva_ 指向这里
```

### Step 7: `GetCumsumForMMAIV` — 仅 core 0

```
DataCopy: MTE2 逐行读所有 EP 行的 token counts → UB (每行 expertPerRank 个 int32)
          布局 stride 已 128 对齐，无需 DataCopyPad
Vector Add: EP 行的 prefix sum: row[i] += row[i-1]
DataCopy: MTE3 逐行写回 cumsumMM 表

输出:
  cumsumMM[dstEpIdx * expertPerRank + expertGroup]
  = 所有 rank 在某个 expert group 的累计 token 数
```

### Step 8: prevSum 初始化 — core 0..EP-1

```cpp
core 0..EP-1: prevSum = preSumBeforeRank[coreIdx * expertPerRank]
core 4..47:    prevSum = 0 (不参与)
```

### Step 9: SyncAll → CrossCoreSetFlag → AIC 开始 GMM1

```
SyncAll<true>()                                ← 等所有人到齐
CrossCoreSetFlag(syncgmm1Idx=0)               ← 通知 AIC: dispatch 第 0 组数据就绪
```

**AIC 收到信号**: `CrossCoreWaitFlag<0x2>(0)` 通过，GMM1 开始。

### Step 10: Dispatch Loop — 数据搬运

```
for each expert group (0..expertPerRank-1):
  for each dstEpIdx (coreIdx; dstEpIdx < EP; dstEpIdx += 48):
    ← 每 core 只处理 1 个 dstEpIdx

    从 cumsumMM 表查询:
      currentM = cumsumMM[(EP-1)*expertPerRank + group]  // 该 expert 的总 token 数
      rowStart = cumsumMM[(dstEpIdx-1)*expertPerRank + group] + prev
      rows = tokenPerExpert[dstEpIdx][selfRank][group]   // 从 dstEpIdx 读多少个 token
      rowSrc = prevSum                                   // 在源端 (MOE workspace) 的起始偏移

    远端 dispatch (dstEpIdx != self):
      VECIN DataCopyPad batch: 从 remoteMoeGva_[dstEpIdx] + offset 批量读 4 token
      MTE3 DataCopy per token: 写到本地 gmA (GMM1 输入)
      DataCopyPad per-token scale → gmPerTokenScale1
      ping-pong double-buffer

    本地 dispatch (dstEpIdx == self):
      MTE2→MTE3 ping-pong: 本地 MOE workspace → UB → gmA

  SyncAll<true>()                                ← 等该组所有 core 搬运完成
  CrossCoreSetFlag(syncgmm1Idx++)               ← 通知 AIC: 该组数据就绪
  prevGroupSum1 += currentM
```

**数据搬运量 (EP=4, bs=128, K=7168)**:
- 每个 token: K + 512 = 7680 个 bf16 = 15KB
- 每个 rank 约 256 个 token × 15KB ≈ 3.8MB
- 总搬运量 ≈ 3.8MB per rank (dispatch) + 对称 (combine)

**core 4-47**: dispatch loop 中什么都不做，stride loop 不进，等 SyncAll。

### Step 11: Copy ExpertTokenNums — core 0

```cpp
core 0: CopyGMToGM(cumsumMM 末行 → ptrExpertTokenNums)
        双缓冲 MTE2→MTE3, 32KB per ping-pong buffer
```

### Step 12: SwiGLU Epilogue — 所有 core

```
CrossCoreWaitFlag(SYNCFLAGC2V)    ← 等 AIC GMM1 算完
```

**AIC 在干嘛**: GMM1 在算每个 expert group 的 W1·x。算完后就 `CrossCoreSetFlag(SYNCFLAGC2V)` 通知 AIV。

```
SwiGLU Epilogue 1 (dequantSum1 个 token):
  反量化 gmC (int8 → bf16)
  SiLU 激活
  逐 token 乘 scale
  写结果 → gmPermutedToken

SwiGLU Epilogue 2 (dequantSum2 个 token, expert group 对半分):
  同上

Finalize()
```

然后 AIV 发 `CrossCoreSetFlag(SYNCFLAGV2C)` — **通知 AIC 可以开始 GMM2**。

### Step 13: `CombineSetFlag` — 所有 core

设置 MTE2/MTE3 和 V pipe 之间的同步 flag:
```
V_MTE2: EVENT_ID 0,1,2,3
S_MTE2: EVENT_ID 2,3
MTE3_V: EVENT_ID 0,1
```
为 CombineV2 的流水线同步做准备。

### Step 14: `CombineV2` — 远端数据写回 (全部 48 AIV)

CombineV2 不再是每个 core 负责一个 dstEpIdx，而是用 tile 调度器把 GMM2
输出的 tile 行分给 48 个 AIV core（subblock 0 和 subblock 1 各负责一半行）。

```
for each expert group:
  从 cumsumMM 查该 expert 的 token 数 → 创建 tile 调度
  tile 行平分给 subblock 0 和 subblock 1 的 24 个 core: 两个 subblock 并行
  每个 core 拿到自己的 tile 行后:
    for dstEpIdx = 0..EP-1:                    ← 每个 core 遍历所有 dstEpIdx
      len = tokenPerExpert[dstEpIdx][selfRank][group]
      若 len = 0 → 跳过
      从 gmC2 (本地, GMM2 输出) 反量化
      MTE3 DataCopy → remoteCombineGva_[dstEpIdx] (远端 combine workspace, via HCCS)
  preSrcExpertSum += currentExpertM

Finalize() — 等所有 tile 完成
```

`remoteCombineGva_[dstEpIdx]` 是 CrossRankSync 阶段算好的各 rank combine workspace 基址，
加上 expert 内偏移后即为远端写地址。

### Step 15: CombineDone — 同步 + Unpermute (24 core)

```
SyncAll<true>()                  ← 等所有 48 core 的 CombineV2 完成

core 0 (subblock 0):
  ZbalStateFlagSet: 本地 combine-done flag → 远端 rank 可见

subblock 1 (24 core):            ← 并行: core 0 写 flag 的同时 subblock 1 开始 poll
  for each remote dstEpIdx:
    VECIN DataCopy 32B → UB (bypass L2, 无需 DCCI)
    直到 flag == crossRankFlagValue_
  PipeBarrier<PIPE_ALL>()
  MoeTokenUnpermute: 把按 expert 排列的 combine 结果恢复原始 token 顺序 → 写最终输出

subblock 0 其余 core (23 core):
  空闲 — 完成 SyncAll 后直接返回
```

---

## AIC 视角: GMM1 和 GMM2

### GMM1 (24 core)

```
伪代码:
  等 AIV 发 CrossCoreSetFlag(syncgmmIdx=0)
  for each expert group:
    等 AIV dispatch 完这组数据 (CrossCoreWaitFlag)
    如果该组的 token 数 > 0:
      BlockMmad:
        输入: gmA (INT8 tokens, K)
        权重: gmWeight1 (INT8, K × N, NZ format)
        输出: gmC (INT8, M × N)
        配合: gmPerTokenScale1 → per-token dequant
    每 epilogueGranularity 组后:
      SynchronizeBlock()
      Finalize() → CrossCoreSetFlag(SYNCFLAGC2V)
      通知 AIV SwiGLU 可以处理
```

**BlockMmad 内部**:
- 将 GM 数据分块调入 L1 (GM→L1 DMA)
- Cube 单元做 INT8 矩阵乘累加
- 结果写回 GM

### GMM2 (24 core)

```
伪代码:
  等 AIV 发 CrossCoreSetFlag(SYNCFLAGV2C)
  for each expert group:
    BlockMmad:
      输入: gmPermutedToken (bf16, M × K2)
      权重: gmWeight2 (INT8, K2 × N2, NZ format)
      输出: gmC2 (INT8, M × N2)
      配合: gmPerTokenScale2 → per-token dequant
      用 syncLoopIdx 做 SwiGLU→GMM2 流水线同步
  SynchronizeBlock()
```

---

## 时间线: AIV ↔ AIC 流水线

```
时间 →
──────────────────────────────────────────────────────────────────────────
AIV: Init→Routing→PubMeta→Sync→DispatchG0→DispatchG1→...→SwiGLU→Combine→Done
                               ↓         ↓                 ↑
AIC: (等信号)──────────────→GMM1 G0→GMM1 G1→...→GMM1尾→GMM2→...
                             ↑        ↑              ↑      ↑
                           CoreSet  CoreSet       SYNCFLAG SYNCFLAG
                           Flag G0  Flag G1       C2V      V2C
                                                 (from AIV SwiGLU)
──────────────────────────────────────────────────────────────────────────
```

**AIV 48 core 分工**:
- EP 个 core (0..3): 做 dispatch、PublishMetaSlice push
- core 0: 做 cumsum、CopyGMToGM expertTokenNums、combine-done flag set
- subcore 1 (24 core): combine-done flag poll + unpermute
- 其余 core: 大量时间 idle，在 SyncAll 处等待

**AIC 24 core**: 全部参与 GMM1 和 GMM2，按 expert group 粒度与 AIV 流水配合

**已实施的优化 (P0)**:
- P0-1: CrossRankSync flag poll → MTE2 DataCopy 统一 record (去除轮询 DCCI)
- P0-2: CombineDone flag poll → VECIN (去除轮询 DCCI)

**性能瓶颈**:
- AIV SwiGLU 等待 GMM1 尾部 (bs32 时 dispatch 88us > GMM1 322us, AIV 干等 234us)
- GVA 批量读仍有 DCCI per cache line (一次性, 非轮询)
- 与 deep-ep (shmem) 的差距主要来自:
  - GetZbalStateAddr 远程地址计算 (GM 读 peerGroupRank2WorldRank)
  - SyncAll 跨 48 core 全 barrier (shmem 用更轻量同步)
  - HCCS 带宽限制 (dispatch/combine 数据搬运)

---

## 辅助理解的例子

### 例 1: CrossRankSync 中的 prevSum (prefix sum of token counts)

**场景**: EP=2, expertPerRank=2 (总共 4 专家, 每个 rank 2 个), 当前是 rank 1

rank 0 的 record 中 token counts: `[e0=3, e1=5, e2=7, e3=2]`
(每个元素 = 从 rank 0 发往该 expert 的 token 数)

**计算 prevSumBuf** (遍历 `i = 0..(rank+1)*expertPerRank = 0..3`):

```
i=0: i >= expertPerRank(=2)? No.
     prevSum += 3 → prevSum = 3            # e0 的 tokens

i=1: i >= 2? No.
     prevSum += 5 → prevSum = 8            # e0 + e1

i=2: i >= 2? Yes.
     prevSumBuf[0] = 8  ← 记录!         # expert 2 前面有 8 个 token
     prevSum += 7 → prevSum = 15           # e0 + e1 + e2

i=3: i >= 2? Yes.
     prevSumBuf[1] = 15 ← 记录!         # expert 3 前面有 15 个 token
     prevSum += 2 → prevSum = 17
```

`prevSumBuf = [8, 15]` 写入 `preSumBeforeRank[dstEpIdx * 2 + groupIdx]`。

**dispatch 阶段使用** (搬运 rank 0 的 expert 2、expert 3 的数据到我这里):

```
group 0 (我的 expert 2): rows = 7, rowSrc = preSumBeforeRank[0*2+0] = 8
group 1 (我的 expert 3): rows = 2, rowSrc = preSumBeforeRank[0*2+1] = 15
```

rank 0 的 workspace 中, expert 按顺序排放: e0 tokens → e1 tokens → e2 tokens → e3 tokens。
到 expert 2 起始位置 = e0 + e1 = 8 个 token; 到 expert 3 = e0 + e1 + e2 = 15。

**一句话**: prevSum = 在源 rank workspace 中"我的某个 expert 之前所有 expert"的 token 总数, dispatch 用做读取偏移。

### 例 2: State Window 布局

**EP=4, expertPerRank=16, totalExperts=64**

```
offset 0:          Token counts (exchange window, 64×4 = 256B)
...
offset 128KB:      PubFlag (512B)
offset 128KB+512:  Rank records (4 × 560B, 32B 对齐)
                     record[0]: [64 counts(256B)|GVA_lo|GVA_hi|flag|pad]
                     record[1]: [64 counts(256B)|GVA_lo|GVA_hi|flag|pad]
                     record[2]: ...
                     record[3]: ...
offset +2240:      (gap)
offset 256KB+512:  Combine GVA slots + done flags
offset 900KB+512:  Soft sync flags
```

metaSlotSize_ = AlignUp((64+3)*4, 32) = AlignUp(268, 32) = 288B (每个 record 288B)

### 例 3: 统一 record 的读写

```
PublishMetaSlice (writer):
  recUb = [3,5,...,0,  GVA_lo=0x..., GVA_hi=0x..., flag=2,  0,0,0,0,0,0,0]
          │            │             │             │         │
          64 个 counts   offset 64    offset 65    offset 66  pad to 72 int32
          (256B)        (4B)         (4B)        (4B)       (24B)
  → 一次 MTE3 DataCopy 写 288B 到远端 state window

CrossRankSync (reader):
  → MTE2 DataCopy 288B → recUb
  → poll flag = recUb[66] 直到匹配
  → 提取 GVA = recUb[64]:recUb[65]
  → 提取 counts = recUb[0..63]
  → 清零 recUb[64..] (GVA/flag/padding)
  → DataCopy recUb[0..71] → tokenPerExpert (128B, 32B 对齐)

### 例 4: GetCumsumForMMAIV — 跨源 rank 的 prefix sum 表

**场景**: EP=2, expertPerRank=2, 我是 rank 1 (持有 expert 2、3)

tokenPerExpert 中每行 (numPerCore=128, 仅前 4 个有效):
```
tokenPerExpert[0][0..3] = [3, 5,  7,  2]   ← rank 0 发往各 expert 的 token 数
                            e0 e1  e2  e3
tokenPerExpert[1][0..3] = [4, 6,  1,  9]   ← rank 1 发往各 expert 的 token 数
```

**只 core 0 调用** `GetCumsumForMMAIV(rankId=1)`:

1) 读所有源 rank 中"发往我的 expert"的 counts:
```
dstEpIdx=0: tokenPerExpertLayout(0, 1, 0) = 0*128 + 1*2 = 2
            → 读 [7, 2]   (发往 e2, e3 的 token)
dstEpIdx=1: tokenPerExpertLayout(1, 1, 0) = 1*128 + 1*2 = 130
            → 读 [1, 9]   (发往 e2, e3 的 token)
tmpBuffer1 = [7, 2,  1, 9]
              dstEpIdx=0  dstEpIdx=1
```

2) Prefix sum 跨源 rank:
```
i=1: tmpBuffer1[2..3] += tmpBuffer1[0..1]
     → [7, 2, 7+1=8, 2+9=11]
```

3) 写入 GM 表 `cumsumMM`:
```
cumsumMM = [7, 2, 8, 11]
            ↑     ↑
            rank0  rank0→1 累计
```

**dispatch loop 如何使用** (每个 core 负责一个源 dstEpIdx):

```
core 0 负责源 rank 0, groupIdx=0 (expert 2):
  rowStart = (0==0?0:cumsumMM[0]+prev) + prevGroupSum1 = 0  ← 在 gmA 中的起始位置
  rowSrc   = prevSum = 8                                    ← 在源 MOE workspace 中的偏移
  rows     = 7 (rank 0 发往 expert 2 的 token 数)

core 1 负责源 rank 1, groupIdx=0:
  rowStart = cumsumMM[0*2+0] + prevGroupSum1 = 7 + 0 = 7   ← rank 0 的 7 个在前, 从 7 开始写
  rowSrc   = prevSum = ...                                  ← rank 1 workspace 中自己的偏移

core 2..47: 没有 dstEpIdx, 不参与
```

**三个偏移的含义**:
- `rowStart`: 输出端偏移 —— 在本地 gmA (GMM1 输入) 中从哪里开始写
- `rowSrc`: 源端偏移 —— 从远端 MOE workspace 的哪里开始读
- `currentM`: 该 expert 的总 token 数 —— 用于 SwiGLU 截断判断

**为什么只 core 0 算**: cumsumMM 是 GM 表, 算一次写入即可, 所有 48 core 直接读。shmem 版本没有独立的 cumsumMM 表, 而是在 dispatch loop 中通过 `prevSum` 线性累加实现等价功能。
