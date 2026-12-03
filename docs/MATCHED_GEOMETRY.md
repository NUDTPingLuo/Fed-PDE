# 配对解空间几何实验

本实验固定客户端样本量和训练池，匹配几何无关的 bin 偏斜，再改变客户端之间的解空间距离。三组均使用 FedAvg，不运行 SB-CFO 或梯度校正，不取代已有的 Dirichlet 系列实验。

## 运行顺序

下列不带 `--match-input` 的命令对应原实验。新增的[同时匹配输入距离的实验](INPUT_MATCHED_GEOMETRY.md)采用新划分和独立结果目录。

下列不带 `--match-input` 的命令对应原实验。新增的[同时匹配输入距离的实验](INPUT_MATCHED_GEOMETRY.md)采用新划分和独立结果目录。

在项目根目录、原有 PyTorch 环境中运行。默认结果根目录为 `results/matched_geometry`。

```bash
# 可选：小数据、CPU、两轮，检查三个阶段是否连通
python geometry_main.py --task burgers --stage all --device cpu --smoke
# Darcy 小样本冒烟使用单独门槛；正式实验不要加此参数
python geometry_main.py --task darcy --stage all --device cpu --smoke --min-gap-fraction 0.005
# Darcy 小样本冒烟使用单独门槛；正式实验不要加此参数
python geometry_main.py --task darcy --stage all --device cpu --smoke --min-gap-fraction 0.005

# 1. 在完整数据上生成并冻结 Burgers 划分，不训练
python geometry_main.py --task burgers --stage partition

# 2. 读取冻结划分，在共同初始化做单轮 1 步和 5 步更新探测
python geometry_main.py --task burgers --stage probe --device cuda:0

# 可选：同一划分上的独立 100 轮流程检查，不用于选划分
python geometry_main.py --task burgers --stage train --rounds 100 --device cuda:0

# 3. 正式实验，三组 × 五种子 = 15 个 run
python geometry_main.py --task burgers --stage train --device cuda:0

# 4. 用相同验收规则在 Darcy 上复现
python geometry_main.py --task darcy --stage partition
python geometry_main.py --task darcy --stage probe --device cuda:0
python geometry_main.py --task darcy --stage train --device cuda:0
```

在 PyCharm 中将脚本设为 `geometry_main.py`，把脚本名后的参数复制到 Parameters。工作目录为项目根目录。Darcy 默认使用 PDEBench `2D_DarcyFlow_beta0.01_Train.hdf5`；若数据放在外部目录，在每一阶段传入相同的 `--data-path`。也可以用 `--dry-run` 查看计划，不生成文件。

默认 Burgers 黏性为 0.005，训练／测试 800／500、每客户端 80 样本；Darcy 为 2000／500、每客户端 200 样本。两者都有独立的 100 样本探测验证集：Burgers 使用独立生成种子，Darcy 使用原有数据置换中跟在原测试集之后的样本，不改变原训练与测试索引。验证集不参与聚类、分配或训练。Darcy 文件须至少含 2600 个样本。正式训练沿用样本量加权、10 客户端全参与、Adam 余弦 0.001 → 0.0001、batch size 16、5 本地步、1000 轮，以及种子 0、1、42、999、2026。短跑的余弦周期随轮数改变，不能续接成 1000 轮的实验。

## 划分验收

- `iid` 是现有的分层等容量基准。`low`／`high` 是匹配设计，不是两个 `alpha`。成对交换整数 bin 配额时精确保持每客户端总量和每 bin 总量，组内无放回并使用所有训练样本。
- 两组的平均两两总变差距离均至少 0.12，差值最多 0.02。排序后的两两 TV 与每客户端归一化熵，分布平均绝对差分别不超过 0.06 和 0.08。这些是设计容差，不是统计检验或领域通用阈值。
- 对有限候选进行投影距离预筛，然后用现有的精确离散传输求解器在最多 64 对入围候选上评估。合格的精确距离差至少为该任务 bin 中心最大距离的 2.5%。距离阈值相同不意味着两任务的原始距离可以直接比较。程序不保证找到全局最优配对。
- 另记录在同一划分上的 `input_sample_w1` 和 `response_sample_w1`。它们对每客户端最多抽取 32 个样本，按同一空间内的池内平均距离归一化。它们是补充诊断，不参与挑选划分；不能把它们与中心传输距离的数值直接相减。
- 若任何种子未通过，保存候选审计后停止，不自动放宽阈值、不删除该种子。若仅扩大搜索预算或改研究阈值，使用新的 `--output-dir`，并在所有阶段一致传参。不能用已知的模型性能来调阈值或挑划分。已有新任务若没有参加拟合指标，可用于复现方向；仅两档划分不足以比较跨新划分的风险预测能力。

## 输出

- `partitions/seed_*.json`：冻结的三组样本索引、bin 计数、匹配审计和数据指纹；`partition_metrics.csv`：逐种子逐组距离与偏斜。自选种子列表使用带后缀的 CSV。
- `probe_*/probes.csv`：全样本梯度方差、与 IID 的聚合参数更新距离，以及独立验证集 MSE 的有符号差。探测从相同模型与空 Adam 状态出发，不改变训练轨迹。每个探测步数重复三次 minibatch 抽样；重复抽样应在种子内汇总，不当作额外独立种子。默认不做后期检查点探测。
- `train_r1000_*/rounds.csv`：逐种子、分组和检查点的相对 L2 测试误差及梯度／更新诊断。`paired_summary.csv`：最终轮的 high−low、low−IID、high−IID 差值（百分点），置信区间按种子配对计算；单种子不报告区间。高减低为主要对比；多个探索性区间未做多重比较调整。
- 同一正式命令可以重启，完成的种子/组会跳过。从未完成的组重新开始，不从中间轮次接续。训练保存独立目录与设置指纹；不覆盖旧的论文实验。不要并行运行会写入同一结果目录的命令。
