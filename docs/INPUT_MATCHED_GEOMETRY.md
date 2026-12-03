# 相同输入距离下的解空间几何对照

问题：在每个客户端样本数相同、bin 比例偏斜接近、输入场的客户端间运输距离也接近时，解空间距离较大的划分是否仍出现更大的联邦更新偏离？Low/High 指解距离，不是两个 α。分层 IID 仅作训练参照，不参与匹配。实验沿用原任务、五个种子、训练池和评估协议，使用新的候选搜索种子及 bin 内样本队列。

## 正式运行（项目根目录，FL 环境）

```bash
python geometry_main.py --match-input --task burgers --stage partition
python geometry_main.py --match-input --task darcy --stage partition

python geometry_main.py --match-input --task burgers --stage probe --device cuda:0
python geometry_main.py --match-input --task darcy --stage probe --device cuda:0

python geometry_main.py --match-input --task burgers --stage train --device cuda:0
python geometry_main.py --match-input --task darcy --stage train --device cuda:0
```

默认五个 seed 为 0、1、42、999、2026，各任务 10 个客户端、5 个本地步、1000 轮。划分在 CPU 上运行，Darcy 的完整输入距离计算更慢，会打印候选进度。也可对单个任务使用 `--stage all`。如要改 Darcy 数据位置，在每一阶段都传入相同的 `--data-path`。PyCharm 选脚本 `geometry_main.py`，Parameters 填写上述命令中脚本名之后的部分。

## 划分如何验收

- 每个候选先固定真实样本索引，保留训练池、每个 bin 总量及每客户端容量。沿用原实验对平均 TV、排序 TV 和客户端熵分布的约束。
- 对所有训练输入取展平场的欧氏距离，以整个训练池所有无序样本对的平均距离归一化。对每对等容量客户端，用全部输入样本做一对一最小代价匹配，得到精确的**经验** W1；Burgers 每客户端 80 个，Darcy 每客户端 200 个。这不是总体分布的精确距离，也不是原来的 32 样本估计。
- 10 个客户端给出 45 个距离；Low/High 的平均距离绝对差不超过 0.01，两套排序后距离列表的平均绝对差不超过 0.03。这里匹配的是距离分布，而不是要求特定编号的客户端一一对应，更不是使全部输入分布相同。上述阈值是设计容差，不是显著性水平。
- 仅在同时通过比例与输入条件的候选对中按投影解距离差预筛，最多对 64 对计算精确的 solution-bin W1，选出差最大的合格对。正向解距离差至少为本任务 bin 中心直径的 2.5%。全程不看梯度、验证误差或测试误差。冻结前在最终索引上再次核对输入约束和解距离差。
- 若某个种子找不到合格对，会保留失败审计并阻止当前任务这批种子的训练；不删种子、不自动放宽门槛。有限搜索失败不等于数学上不可分。可另设目录扩大候选预算，但应记录版本、对全部种子使用同一方案，不依据训练结果选择划分。

## 结果与判读

默认输出 `results/input_matched_geometry/{burgers_nu0p005,darcy}/`，不写入原实验目录。不要把旧的训练目录用作新实验的 `--output-dir`。旧结果可直接分析；原训练入口保留源码指纹检查，不要为跳过指纹检查而改旧 manifest。

1. **划分验收**：`partitions/seed_*.json` 记录容差、通过各关卡的候选对数、输入平均距离差、输入距离分布差、精确解距离差及分配索引。`partition_metrics.csv` 中验收指标为 `full_input_w1`；原 `input_sample_w1` 仅作描述。
2. **主要训练对比**：在 `probe_*/paired_probe_summary.csv` 看 `local_steps=5`、`metric=update_distance_to_iid` 的 high−low。它表示相对于同一 IID 更新，High 是否偏离得更远；正值不是性能损失。每个 seed 内先平均三次 minibatch 重复，再跨五个 seed 做配对区间。从 `probes.csv` 可复核。初始梯度分歧和单轮验证 MSE 为补充指标。
3. **长期后果**：看 `train_r1000_*/paired_summary.csv` 的 high−low 最终相对 L2 误差差，单位为百分点。报告逐种子效应和配对 95% t 区间；其余检查点仅用于描述轨迹。不把多指标中任一正值当作成功条件。

两项任务的 Low/High 均能分开、且 High 的更新偏离仍较大，支持解几何包含所选输入距离与 bin 偏斜未概括的训练相关信息。若仅划分可分开，不代表训练响应也不同；若最终误差区间跨零，也不能据此断言等效。该配对实验不检验所有输入表征，更不是跨新任务的预测验证。

仅检查小数据流水线（不产生正式证据）：

```bash
python geometry_main.py --match-input --task burgers --stage all --smoke --device cpu
python geometry_main.py --match-input --task darcy --stage all --smoke --min-gap-fraction 0.005 --device cpu
```

Darcy 的 48 样本 smoke 用较低的解距离门槛测试训练路径。不要把该参数带入正式实验。如果该 smoke 目录中已有其他门槛的冻结文件，请指定新的临时输出根目录。
