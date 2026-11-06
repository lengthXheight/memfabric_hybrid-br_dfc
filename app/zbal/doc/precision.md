## Prefill


### 精度

|chip|kernel|token|experts|EP|hidden|ffn-dim|topk|quant|precision|
|----|------|-----|-------|--|------|-------|----|-----|---------|
|A3  |dfc   |512  |256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |8192 |256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |16384|256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |1024 |256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |8 |2048  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |8 |4096  |4096   |8   |int8 |Y        |
|A3  |dfc   |1024 |256    |8 |7168  |4096   |6   |int8 |Y        |
|A3  |dfc   |1024 |384    |8 |5120  |2304   |6   |int8 |Y        |
|A3  |dfc   |512  |256    |16|7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |1024 |256    |16|7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |16|7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |8192 |256    |16|7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |16384|256    |16|7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |16|2048  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |16|4096  |4096   |8   |int8 |Y        |
|A3  |dfc   |2048 |256    |16|7168  |4096   |4   |int8 |Y        |
|A3  |dfc   |1024 |256    |16|7168  |4096   |6   |int8 |Y        |
|A3  |dfc   |1024 |384    |16|5120  |2304   |6   |int8 |Y        |
|A3  |dfc   |2048 |256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |4096 |256    |8 |7168  |4096   |8   |int8 |Y        |
|A3  |dfc   |4096 |256    |16|7168  |4096   |8   |int8 |Y        |
|A5  |dfc   |512  |256    |8 |7168  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |8192 |256    |8 |7168  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |16384|256    |8 |7168  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |2048 |256    |8 |2048  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |2048 |256    |8 |4096  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |1024 |256    |8 |7168  |4096   |6   |e4m3 |Y        |
|A5  |dfc   |8192 |256    |8 |7168  |4096   |6   |e4m3 |Y        |
|A5  |dfc   |1024 |256    |8 |7168  |4096   |6   |e5m2 |Y        |
|A5  |dfc   |1024 |384    |8 |5120  |2304   |6   |e4m3 |Y        |
|A5  |dfc   |8192 |384    |8 |5120  |2304   |6   |e4m3 |Y        |
|A5  |dfc   |1024 |384    |8 |5120  |2304   |6   |e5m2 |Y        |
|A5  |dfc   |512  |256    |8 |7168  |4096   |8   |e5m2 |Y        |
|A5  |dfc   |16384|256    |8 |7168  |4096   |8   |e5m2 |Y        |
|A5  |dfc   |8192 |256    |8 |7168  |4096   |16  |int8 |Y        |
|A5  |dfc   |2048 |256    |8 |2048  |4096   |16  |int8 |Y        |
|A5  |dfc   |1024 |256    |8 |4096  |1536   |16  |int8 |Y        |
|A5  |dfc   |1024 |128    |8 |2048  |1536   |16  |int8 |Y        |
|A5  |dfc   |8192 |256    |8 |7168  |4096   |16  |e4m3 |Y        |
|A5  |dfc   |2048 |256    |8 |2048  |4096   |16  |e4m3 |Y        |
|A5  |dfc   |1024 |256    |8 |4096  |1536   |16  |e4m3 |Y        |
|A5  |dfc   |1024 |128    |8 |2048  |1536   |16  |e4m3 |Y        |
|A5  |dfc   |512  |256    |8 |7168  |4096   |16  |e5m2 |Y        |
|A5  |dfc   |16384|256    |8 |7168  |4096   |16  |e5m2 |Y        |
|A5  |dfc   |16384|256    |8 |7168  |4096   |16  |e4m3 |Y        |
|A5  |dfc   |2048 |256    |8 |7168  |4096   |8   |e4m3 |Y        |
|A5  |dfc   |4096 |256    |8 |7168  |4096   |8   |e4m3 |Y        |

### DeepSeek v4.1 Flash

|chip|kernel|token|experts|EP|hidden|ffn-dim|topk|quant|staged(us)|sgldfc(us) |sgl-ws(GiB)|dfc-bal(us)|dfc-ws(GiB)|gain(%)|
|----|------|-----|-------|--|------|-------|----|-----|----------|-----------|-----------|-----------|-----------|-------|
|A3  |dfc   |2048 |256    |8 |5120  |2304   |6   |int8 |5668.7    |3854.3     |           |2993.0     |1.36       |28.8   |
|A3  |dfc   |4096 |256    |8 |5120  |2304   |6   |int8 |9578.1    |7356.9     |           |5404.0     |1.79       |36.1   |
|A3  |dfc   |8192 |256    |8 |5120  |2304   |6   |int8 |19236.4   |14449.1    |           |10018.8    |2.65       |44.2   |
|A3  |dfc   |2048 |256    |16|5120  |2304   |6   |int8 |5545.6    |3271.4     |           |3230.8     |1.01       |1.3    |
|A3  |dfc   |4096 |256    |16|5120  |2304   |6   |int8 |10390.4   |7045.3     |           |5294.5     |1.44       |33.1   |
|A3  |dfc   |8192 |256    |16|5120  |2304   |6   |int8 |22155.8   |14481.6    |           |9990.4     |2.30       |45.0   |
|A5  |dfc   |2048 |256    |8 |5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |2944.4     |1.36       |-      |
|A5  |dfc   |4096 |256    |8 |5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |4902.0     |1.79       |-      |
|A5  |dfc   |8192 |256    |8 |5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |8364.0     |2.65       |-      |
|A5  |dfc   |2048 |256    |16|5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |4096 |256    |16|5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |8192 |256    |16|5120  |2304   |6   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |2048 |256    |8 |5120  |2304   |6   |int8 |3244.9    |Unsupported|           |-          |-          |-      |
|A5  |dfc   |4096 |256    |8 |5120  |2304   |6   |int8 |5380.4    |Unsupported|           |-          |-          |-      |
|A5  |dfc   |8192 |256    |8 |5120  |2304   |6   |int8 |9652.3    |Unsupported|           |-          |-          |-      |

#### GLM-5.3 MoE（hidden 6144 / ffn-dim 2048 / experts 256；其余同上一张表）

|chip|kernel|token|experts|EP|hidden|ffn-dim|topk|quant|staged(us)|sgldfc(us) |sgl-ws(GiB)|dfc-bal(us)|dfc-ws(GiB)|gain(%)|
|----|------|-----|-------|--|------|-------|----|-----|----------|-----------|-----------|-----------|-----------|-------|
|A3  |dfc   |2048 |256    |8 |6144  |2048   |8   |int8 |7254.1    |5389.9     |           |4096.5     |1.66       |31.6   |
|A3  |dfc   |4096 |256    |8 |6144  |2048   |8   |int8 |13049.9   |10490.8    |           |7640.3     |2.31       |37.3   |
|A3  |dfc   |8192 |256    |8 |6144  |2048   |8   |int8 |26195.6   |20761.4    |           |14461.9    |3.62       |43.6   |
|A3  |dfc   |2048 |256    |16|6144  |2048   |8   |int8 |6945.5    |5264.6     |           |4305.3     |1.29       |22.3   |
|A3  |dfc   |4096 |256    |16|6144  |2048   |8   |int8 |15944.6   |10747.7    |           |7659.8     |1.94       |40.3   |
|A3  |dfc   |8192 |256    |16|6144  |2048   |8   |int8 |24652.2   |21901.1    |           |14704.0    |3.25       |49.0   |
|A5  |dfc   |2048 |256    |8 |6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |3681.2     |1.66       |-      |
|A5  |dfc   |4096 |256    |8 |6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |6524.6     |2.31       |-      |
|A5  |dfc   |8192 |256    |8 |6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |11980.1    |3.62       |-      |
|A5  |dfc   |2048 |256    |16|6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |4096 |256    |16|6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |8192 |256    |16|6144  |2048   |8   |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |2048 |256    |8 |6144  |2048   |8   |int8 |待测       |Unsupported|           |待测       |-          |-      |
|A5  |dfc   |4096 |256    |8 |6144  |2048   |8   |int8 |待测       |Unsupported|           |待测       |-          |-      |
|A5  |dfc   |8192 |256    |8 |6144  |2048   |8   |int8 |待测       |Unsupported|           |待测       |-          |-      |

#### Kimi K3 MoE（hidden 3584 = routed_expert_hidden_size / ffn-dim 3072 / experts 896 / topk 16；其余同上）

|chip|kernel|token|experts|EP|hidden|ffn-dim|topk|quant|staged(us)|sgldfc(us) |sgl-ws(GiB)|dfc-bal(us)|dfc-ws(GiB)|gain(%)|
|----|------|-----|-------|--|------|-------|----|-----|----------|-----------|-----------|-----------|-----------|-------|
|A3  |dfc   |2048 |896    |8 |3584  |3072   |16  |int8 |9953.1    |Unsupported|           |7112.0     |2.81       |-      |
|A3  |dfc   |4096 |896    |8 |3584  |3072   |16  |int8 |17749.9   |Unsupported|           |10474.4    |3.72       |-      |
|A3  |dfc   |8192 |896    |8 |3584  |3072   |16  |int8 |34280.7   |Unsupported|           |17989.4    |5.55       |-      |
|A3  |dfc   |2048 |896    |16|3584  |3072   |16  |int8 |13000.0   |Unsupported|           |N/A(UB)    |-          |-      |
|A3  |dfc   |4096 |896    |16|3584  |3072   |16  |int8 |21330.1   |Unsupported|           |N/A(UB)    |-          |-      |
|A3  |dfc   |8192 |896    |16|3584  |3072   |16  |int8 |42172.8   |Unsupported|           |N/A(UB)    |-          |-      |
|A5  |dfc   |2048 |896    |8 |3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |6755.3     |2.81       |-      |
|A5  |dfc   |4096 |896    |8 |3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |9971.9     |3.72       |-      |
|A5  |dfc   |8192 |896    |8 |3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |16672.4    |5.55       |-      |
|A5  |dfc   |2048 |896    |16|3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |4096 |896    |16|3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |8192 |896    |16|3584  |3072   |16  |e4m3 |Unsupported|Unsupported|           |待测       |-          |-      |
|A5  |dfc   |2048 |896    |8 |3584  |3072   |16  |int8 |待测       |Unsupported|           |待测       |-          |-      |
|A5  |dfc   |4096 |896    |8 |3584  |3072   |16  |int8 |待测       |Unsupported|           |待测       |-          |-      |
|A5  |dfc   |8192 |896    |8 |3584  |3072   |16  |int8 |待测       |Unsupported|           |待测       |-          |-      |

## Decode

|chip|kernel|token|experts|EP|hidden|ffn-dim|topk|quant|precision|sgldfc(us) |sgl-fused(us)|dfc(us)|gain(%)|
|----|------|-----|-------|--|------|-------|----|-----|---------|-----------|-------------|-------|-------|
|A3  |dfc   |1    |256    |8 |7168  |4096   |8   |int8 |Y        |363.4      |Unsupported  |427.4  |-15.0  |
|A3  |dfc   |5    |256    |8 |7168  |4096   |8   |int8 |Y        |706.8      |Unsupported  |864.7  |-18.3  |
|A3  |dfc   |16   |256    |8 |7168  |4096   |8   |int8 |Y        |857.6      |Unsupported  |1094.4 |-21.6  |
|A3  |dfc   |256  |256    |8 |7168  |4096   |8   |int8 |Y        |1469.1     |Unsupported  |2068.3 |-29.0  |
|A3  |dfc   |5    |256    |8 |2048  |4096   |8   |int8 |Y        |285.7      |Unsupported  |376.3  |-24.1  |
|A3  |dfc   |5    |256    |8 |4096  |4096   |8   |int8 |Y        |437.4      |Unsupported  |532.1  |-17.8  |
|A3  |dfc   |32   |384    |8 |5120  |2304   |6   |int8 |Y        |562.0      |Unsupported  |756.4  |-25.7  |
|A5  |dfc   |1    |256    |8 |7168  |4096   |8   |e4m3 |Y        |Unsupported|待补         |357.7  |-      |
|A5  |dfc   |5    |256    |8 |7168  |4096   |8   |e4m3 |Y        |Unsupported|待补         |844.0  |-      |
|A5  |dfc   |16   |256    |8 |7168  |4096   |8   |e4m3 |Y        |Unsupported|待补         |1034.7 |-      |
|A5  |dfc   |256  |256    |8 |7168  |4096   |8   |e4m3 |Y        |Unsupported|待补         |1320.4 |-      |
|A5  |dfc   |5    |256    |8 |2048  |4096   |8   |e4m3 |Y        |Unsupported|待补         |310.2  |-      |
|A5  |dfc   |5    |256    |8 |4096  |4096   |8   |e4m3 |Y        |Unsupported|待补         |500.8  |-      |
|A5  |dfc   |1    |256    |8 |7168  |4096   |8   |e5m2 |Y        |Unsupported|待补         |358.0  |-      |
|A5  |dfc   |1    |256    |8 |7168  |4096   |6   |e4m3 |Y        |Unsupported|待补         |362.9  |-      |
|A5  |dfc   |1    |384    |8 |5120  |2304   |6   |e4m3 |Y        |Unsupported|Unsupported  |182.0  |-      |
|A5  |dfc   |32   |384    |8 |5120  |2304   |6   |e4m3 |Y        |Unsupported|Unsupported  |703.3  |-      |
|A5  |dfc   |32   |384    |8 |5120  |2304   |6   |e5m2 |Y        |Unsupported|Unsupported  |702.8  |-      |

- 判定口径、列配方、待测/(o) 与全部勘误说明沉淀于记忆文件：dfc-precision-notes.md
- A3 decode 行 2026-11-06 起为 normal 路由口径（a31 同窗口实测 dfc+sgldfc）；sgl-fused 在 A3 受 experts/rank<=aivNum/2(24) 限制，表内 epr=32/48 均 Unsupported
- staged = deep_ep.dispatch + npu_grouped_matmul_swiglu_quant_v2 + npu_grouped_matmul + deep_ep.combine, dispatch support only int8
- sgldfc = sgl-kernel-npu.dispatch_ffn_combine, only A3 int8
- sgl-fused = sgl-kernel-npu.fused_deep_moe
- gain(%) = (sgldfc / dfc - 1) x 100