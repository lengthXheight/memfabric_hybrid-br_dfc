# DFC GM flag / CrossCore flag 微基准

## 运行计划

1. 在有空闲 Ascend A5 卡的 Linux 机器上，把本目录同步到 `br_dfc_crossflag` 工作树。加载该机的 CANN 环境，
   确认 `ASCEND_HOME_PATH` 指向支持 `bisheng -xasc --npu-arch=dav-3510` 的 Toolkit。
   构建沿用 [ZBAL A5 FKL](../../app/zbal/fkl/CMakeLists.txt) 的编译器与库，单卡即可运行。

   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh  # 按本机安装路径调整
   npu-smi info
   ```

2. 在仓库根目录先用 16 轮检查握手。第一个参数 `0` 是进程可见的 NPU device ID，按需替换。
   成功时退出码为 0，CSV 中各有一行 `gm` 和 `crosscore` 数据。

   ```bash
   bash benchmark/dfc_crossflag/run.sh 0 16 1 0
   ```

3. 在同一张卡上采集性能。四个参数依次为 device ID、每次 launch 的往返轮数、每种模式的样本数、每种模式的预热次数。

   ```bash
   bash benchmark/dfc_crossflag/run.sh 0 10000 20 3 > flag-bench.csv
   ```

   CSV 记录各样本的总 cycle 和平均 `cycles_per_round`。终端显示每种模式的 p50、p95（按样本均值计算，使用
   nearest-rank）和 GM / CrossCore p50 比值。比值大于 1 表示本次测试中硬件路径的往返 cycle 更少。
   运行默认限时 120 秒，可用 `FLAG_BENCH_TIMEOUT_SECONDS` 调整。运行失败时以非零状态退出。

## 测量口径

- 两种模式都在同一个混合核 kernel 中使用 1 个 AIC 和 2 个 AIV。每轮 AIC 发起一次请求，等待两条 AIV lane 各回一次确认，
  然后开始下一轮。预热和采样都交替先测的模式。host 每次 launch 都清零 GM 并校验两条 lane 的完成状态。
- `gm` 用 GM 槽记录递增轮次。发布方写入后清理缓存行，等待方失效缓存行后重读，未达目标时做 25 cycle 的短自旋退避。
  各槽相隔 128 字节。路径参照 DFC 的 `ZbalStateFlagSet`、`ReadWorkspaceFlag` 和 `SPIN_WAIT_CYCLES`。
- `crosscore` 用 `CrossCoreSetFlag<0x2, PIPE_FIX>` 发 AIC 请求，`CrossCoreSetFlag<0x2, PIPE_MTE3>` 发 AIV
  确认，两端用 `CrossCoreWaitFlag<0x2>` 等硬件计数器。下一轮受上一轮确认约束。
- AIC 用 `GetSystemCycle()` 测整个握手循环。统计窗口从两条 AIV lane 就绪后开始，在写回计时结果之前结束。
  CSV 的 cycle 表示单个 AI Core 上的一次往返同步，适用于对比同步机制。
  DFC 的 dispatch relay 仍需轮询全局 GM 就绪计数，随后进入带反向确认的硬件 flag bank。
  GMM2 到 combine 的 W2 offload 路径仍用 GM 进度槽，其余路径用硬件 flag bank。
