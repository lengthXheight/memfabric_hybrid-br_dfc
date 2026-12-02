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

## DFC 算子级 A/B

微基准的 cycle 数据用于评估握手开销。算子级脚本用同一提交的两份 A3 或 A5 kernel 测量同步方案的总收益。

| 实验组 | Dispatch → GMM1 | GMM2 → Combine |
|---|---|---|
| `legacy` | AIC 按组轮询 GM 就绪计数 | A5 MX FP8 prefill 使用 GM 进度槽，其余普通路径使用单对硬件 flag |
| `current` | AIV 确认 GM 全局就绪后，通过硬件 flag 通知 AIC | 普通路径使用 9 对带反向确认的硬件 flag |

W2 offload 的 GMM2 → Combine 在两组都使用 GM 进度槽。该用例测的是 Dispatch 路径切换的影响。

### 环境与运行

- 使用有 8 张空闲 Ascend A3 或 A5 卡的 Linux 单机，每卡一个 rank。加载对应芯片的 CANN 环境
  （A3 使用 `ascend910_9382` 构建目标，A5 需要支持 `dav-3510`），
  并用同一个 Python 3.10+ 环境构建和运行。Python 环境需要 `torch`、`torch_npu`、`acl`、`numpy`、
  `pip`、`setuptools`、`wheel` 和 `pybind11`。
- 需要 Git、Bash、CMake 3.18+、GCC/G++ 及 Make。仓库构建过程还会拉取 CATLASS 等依赖。
  使用包含实验实现的 Git 提交运行，构建目录和 CANN 路径应避免空白字符。
- 脚本在输出目录内创建独立 worktree，调用仓库的 build wrapper 构建对应芯片的 MemFabric + ZBAL。
  A5 再编译一次 `legacy` FKL，两组使用相同的 host 扩展。A3 的 DFC 随 ZBAL 静态 kernel 库链接进
  `zbal_a3*.so`，因此再构建一次 `legacy` ZBAL wheel，并只替换该扩展，两组共用同一份 MemFabric。
  脚本核验 CMake 开关、产物 SHA-256，每个 worker 校验实际映射的库文件。安装目标在输出目录内。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh  # 按实际安装路径调整
# A3
python3 benchmark/dfc_crossflag/run_dfc_ab.py --chip A3 --devices 0,1,2,3,4,5,6,7
# A5（省略 --chip 时默认 A5）
python3 benchmark/dfc_crossflag/run_dfc_ab.py --chip A5 --devices 0,1,2,3,4,5,6,7
```

默认 `smoke` 跑 INT8 小 batch decode，以及 A3 的 INT8 balanced prefill 或 A5 的 MX FP8 balanced prefill。
A3 的 `--suite full` 还会运行 INT8 shared expert 和偏斜路由的多分组 prefill。
A5 的 `--suite full` 另含 W4A8 和 W2 offload，后者需要机器支持宿主侧 W2 池。
多分组用例关闭均衡，每个 rank 固定 144 组，覆盖 9 对 flag 各通知 15 次后的轮转。
各组先单独做一次 `--check-exact`，检查所有 rank 的输出和专家 token 计数。
测量共三轮，顺序依次是 `legacy → current`、`current → legacy`、`legacy → current`。
每组每轮预热 3 次、采样 10 次。可用 `--warmups`、`--samples`、`--timeout` 调整，
默认每个进程组限时 1,200 秒。

输出默认位于 `output/dfc_ab/run-*`。用 `--reuse-build` 指向包含 `build.json` 的旧输出目录，
可复用构建产物。用 `--case` 只运行指定用例，也可为同一次运行重复传入该选项。

```bash
python3 benchmark/dfc_crossflag/run_dfc_ab.py \
  --chip A5 \
  --reuse-build output/dfc_ab/run-XXXXXX \
  --case mx-prefill --trace

python3 benchmark/dfc_crossflag/run_dfc_ab.py \
  --chip A3 \
  --reuse-build output/dfc_ab/run-YYYYYY \
  --case int8-prefill --trace
```

`--trace` 为每组增加一次独立运行，输出设备 trace JSON 与阶段统计，统计包括
`DFC_GMM1_WAIT`、`DFC_COMBINE_WAIT`，以及从核入口到该 AIC 首次 dispatch 等待结束的时长，
单位为设备 cycle。
构建目录与日志默认保留。清理时先用 `git worktree remove --force <输出目录>/source` 注销构建 worktree，
再按需删除输出目录。复用构建之前须保留原 worktree。

### 结果口径

- `samples.csv` 每行是一组的一次 DFC kernel launch，记录该次最慢 rank 和耗时（µs）。
  各 rank 的原始时间序列保存在用例目录的 `round-*.json`。计时只选 DFC kernel，进程初始化、
  数据生成、精度检查和额外 trace 独立执行。
- `summary.csv` 按轮和按全部样本给出 nearest-rank p50/p95。默认每轮 10 点，单轮 p95 就是该轮最大值。
  `round=all` 每组汇总 30 点。`*_reduction_pct` 按 `100 × (1 - current / legacy)` 计算，正值表示耗时下降。
- 构建提交、芯片类型、kernel SHA-256（A3 为 ZBAL 扩展的 SHA-256）、设备列表和用例参数见 `run.json`。
  脚本在失败时保留已写入的样本和日志，
  并以非零状态退出。标为 `failed` 的用例没有可比较的汇总值。

A3 使用同一套 DFC 同步实现，其硬件 flag bank 的正确性及耗时由该机上的 A/B 实测验证。
本目录原单核微基准 `run.sh` 仍面向 A5。
