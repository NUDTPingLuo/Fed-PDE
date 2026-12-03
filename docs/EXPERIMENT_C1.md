# 实验 C1：改变 Burgers 响应时刻，固定输入、客户端和模型

在项目根目录使用已有 FL 环境运行。无需下载数据，也不依赖实验 B 的结果。

```bash
python experiment_c1.py --smoke --stage all --device cpu
python experiment_c1.py --stage all --device cuda:0
```

正式实验也可分开运行：

```bash
python experiment_c1.py --stage partition
python experiment_c1.py --stage probe --device cuda:0
python experiment_c1.py --stage evaluate
```

默认目录为 `results/experiment_c1/{formal,smoke}/burgers/`。中断后重复原命令，完整池自动跳过，未完成的池重新计算。协议或源码变更时用新 `--output-dir`，分阶段时保持目录一致。不要让多个进程写同一任务目录。

## 设计

- 固定 ν=0.005。正式版新生成 5 个池，每池 800 个初始条件、10 个等容量客户端、48 个按输入构造的划分（实验 B 的随机、低频、高频、原始方向四族，各 12 个）。先冻结全部池；之后每池求解一次，读出 t=0、0.1、0.5、1.0 的四张空间快照。
- 周期边界重复最后一个空间点，模型输入、输出和距离计算统一去掉该点。正式版保留 100 个点。逐元素检查初始状态，并确认每个划分的 t=0 原始输入 W1 与完整解 W1 相差不超过 1e-9。
- DeepONet 的 branch 使用初始场，trunk 只使用空间坐标，不输入时刻。所有池和快照共享同一初始化；不进行参数更新。每个时刻在全部样本上测空间均方误差的梯度，不对不同时刻的目标幅值单独标准化。缓存每条样本梯度，再按客户端取均值。输出梯度分歧 = 客户端梯度方差 / 客户端梯度能量，并保留分子、分母。
- 完整场距离使用等容量客户端间精确经验 W1，并对客户端对取平均；底层欧氏距离按该池、该表示的样本间平均距离归一化。适合比较池内排序，不能据此解释物理振幅衰减。每池每时刻单独在完整解快照上拟合 10 bins，K-means 种子固定，不跨时刻追踪标签。辅助输入指标为低频、高频各自归一化 W1 的等权平均。

## 输出与判读

1. `summary.csv`：优先筛 `baseline=input_w1`。看 `mean_conflict_rate`（输入与完整解排序冲突比例）、`mean_solution_win_on_conflict`（冲突且梯度可分辨时，实测梯度支持完整解的比例）、`mean_bin_preserves_full_on_conflict`（冲突对中解 bin 保留完整解方向的比例，bin 打平不算保留）。另记录 bin 与完整解等指标的 Spearman。各池先计算指标，再对有定义的池等权平均；对应的有效池数同时输出。
2. `by_pool.csv`：逐池的有效对数、冲突数及胜率。归一化指标差值绝对值 ≤1e-4 记为平局。计算冲突率先排除输入或完整解打平的比较对；计算胜率再排除梯度打平的冲突对。有意义的分母为零时留空，故 t=0 原始输入对照的冲突胜率应为空；频谱辅助基线不要求有这一性质。Spearman 基于原数值。时间是配对测量，同池比较对不是独立重复。
3. `measurements.csv`：各池、时刻、划分的原始测量，正式版 960 行。逐池 freeze/probe JSON 与 `protocol.json` 用于审计与续跑。

C1 检验初始化时的排序关系，不评估最终测试误差或 FedAvg 参数更新。冒烟规模仅验证流程。
