# DFC GM flag / CrossCore flag 微基准实验报告

## 1. 实验目的

对比 DFC 中两种核间同步机制在 Ascend A5（dav-3510）单卡上的往返同步开销：

| 模式 | 机制 | 参照实现 |
|------|------|----------|
| `gm` | GM 槽位记录递增轮次，发布后 clean cache line、等待方 invalidate 后重读，未达目标时 25 cycle 短自旋退避，各槽间隔 128 字节 | DFC 的 `ZbalStateFlagSet`、`ReadWorkspaceFlag`、`SPIN_WAIT_CYCLES` |
| `crosscore` | `CrossCoreSetFlag<0x2, PIPE_FIX>` 发 AIC 请求、`CrossCoreSetFlag<0x2, PIPE_MTE3>` 发 AIV 确认，两端用 `CrossCoreWaitFlag<0x2>` 等硬件计数器 | 硬件 flag bank |

目标是量化硬件 flag bank 相对 GM 轮询路径的往返 cycle 收益，为 DFC dispatch relay / GMM2→combine 等路径的同步选型提供数据。

## 2. 实验环境

| 项 | 值 |
|----|----|
| 机器 | SSH `141.61.49.198`（`C01-A10-CPU5`） |
| 架构 | aarch64，Linux 6.6.0（openEuler 24.03 SP4） |
| NPU | Ascend950PR（A5），8 卡，实验使用 device 0 |
| CANN | `/home/pkg/b061/cann-9.1.T560`（`ASCEND_HOME_PATH`） |
| 编译器 | bisheng，`-xasc --npu-arch=dav-3510` |
| 工作树 | `/home/lxh/memfabric_hybrid-br_dfc`（HEAD `e5fb2d07`） |

## 3. 测量口径

- 同一个混合核 kernel 内使用 **1 个 AIC + 2 个 AIV**。每轮 AIC 发起一次请求，等待两条 AIV lane 各回一次确认，然后进入下一轮；下一轮受上一轮确认约束。
- AIC 用 `GetSystemCycle()` 测整个握手循环。统计窗口从两条 AIV lane 就绪后开始，在写回计时结果之前结束。
- host 每次 launch 都清零 GM 并校验两条 lane 的完成状态；预热与采样交替先测的模式，降低 launch 顺序偏差。
- CSV 的 `cycles` 表示单个 AI Core 上的一次往返同步总 cycle，`cycles_per_round = cycles / rounds`。
- p50 / p95 按每种模式的样本均值计算，使用 nearest-rank；比值 = `gm p50 / crosscore p50`，大于 1 表示硬件路径往返 cycle 更少。

## 4. 实验步骤

```bash
# 1) 握手检查（16 轮，1 样本，无预热）
bash benchmark/dfc_crossflag/run.sh 0 16 1 0

# 2) 性能采集（device 0，每 launch 10000 轮，每模式 20 样本，每模式预热 3 次）
bash benchmark/dfc_crossflag/run.sh 0 10000 20 3 > flag-bench.csv
```

两次运行均以退出码 0 结束。

## 5. 实验结果

### 5.1 握手检查

`gm` 与 `crosscore` 各产出一行数据，两条 AIV lane 完成状态与 GM 槽位校验全部通过。

| 模式 | rounds | cycles | cycles/round |
|------|--------|--------|--------------|
| `gm` | 16 | 13242 | 827.625 |
| `crosscore` | 16 | 2266 | 141.625 |

### 5.2 性能采集（10000 rounds × 20 samples）

| 模式 | p50 (cycles/round) | p95 (cycles/round) | 均值 | 最小 | 最大 |
|------|--------------------|--------------------|------|------|------|
| `gm` | 781.890 | 782.132 | 781.998 | 781.651 | 784.065 |
| `crosscore` | 137.807 | 137.863 | 137.816 | 137.768 | 137.876 |

**GM / CrossCore p50 比值 = 5.674x**

两种模式的样本分布都非常集中（极差分别约 2.4 和 0.1 cycles/round），说明测量稳定、无显著抖动。原始数据见同目录 `flag-bench.csv`。

## 6. 分析

- 硬件 flag bank 的单次往返约 **137.8 cycles**，GM 槽位路径约 **781.9 cycles**，前者约为后者的 **1/5.7**。
- GM 路径的固定开销主要来自：写后 cache line clean/invalidate、等待方 invalidate 后重读、以及未达目标时的 25 cycle 短自旋退避；这些在每轮握手都要重复。
- CrossCore 路径由硬件计数器完成请求/确认，AIC 与 AIV 之间无 GM 访存与缓存维护，因此往返延迟显著更低且抖动更小。
- 结论与 README 的定位一致：DFC 的 dispatch relay 仍需轮询全局 GM 就绪计数，随后进入带反向确认的硬件 flag bank；GMM2→combine 的 W2 offload 路径仍用 GM 进度槽，其余路径可优先使用硬件 flag bank。

## 7. 过程中的问题与修正

1. **`run.sh` 行尾问题**：本地仓库检出的 `run.sh` 为 CRLF，同步到远端后执行报 `$'\r': command not found`。已在远端用 `git checkout -- benchmark/dfc_crossflag/run.sh` 恢复为 LF 版本（与 git 一致）。本地 `run.sh` 仍为 CRLF（Windows 检出所致），未改动。
2. **kernel 类型标记**：`-xasc` 自动推导混合核类型失败，链接报
   `the type of kernel function DfcCrossFlagBench auto derivate failed`。
   `KERNEL_TASK_TYPE_DEFAULT` 在 `-xasc` 单源模式下不可用（ZBAL FKL 也用 `#ifndef ZBAL_ASC_BUILD` 屏蔽），改用编译器支持的属性标注 1 AIC + 2 AIV：
   ```cpp
   extern "C" __global__ __aicore__ __mix__(1, 2) void DfcCrossFlagBench(...)
   ```

## 8. 复现注意事项

- 需在有空闲 A5 卡的 Linux 机器上执行，并先 `source` CANN 的 `set_env.sh` 设置 `ASCEND_HOME_PATH`。
- 默认运行限时 120 秒，可用 `FLAG_BENCH_TIMEOUT_SECONDS` 调整；失败以非零状态退出。
- 单卡即可运行；device ID 按实际空闲卡替换（本次为 `0`）。
