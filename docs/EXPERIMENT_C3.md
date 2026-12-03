# C3：哪种距离能排对真实五步本地 Adam 的更新分歧？

实验 B 测初始化处的 MSE 梯度，C3 则从同一广播权重出发，让所有客户端各走五步 Adam。两者是不同的响应变量。C3 不训练 1000 轮，不以最终测试误差或距离 IID 的误差为终点。

## 运行

从项目根目录，在 FL 环境运行：

```bash
python experiment_c3.py --task burgers --smoke --device cuda:0
python experiment_c3.py --task darcy --smoke --device cuda:0
python experiment_c3.py --task burgers --stage all --device cuda:0
python experiment_c3.py --task darcy --stage all --device cuda:0
```

也可按阶段执行（另一任务只需替换任务名）：

```bash
python experiment_c3.py --task darcy --stage partition
python experiment_c3.py --task darcy --stage probe --device cuda:0
python experiment_c3.py --task darcy --stage evaluate
```

Darcy 文件非默认位置时，各阶段用同一 `--data-path`。PyCharm 脚本为 `experiment_c3.py`，Parameters 仅填例如 `--task burgers --stage all --device cuda:0`。结果在 `results/experiment_c3/{formal,smoke}/{burgers,darcy}/`。重启原命令会复用完整池的几何文件和完整“池 × 初始化”的探测；中断的初始化从头计算。配置或受跟踪源码变更时使用新的 `--output-dir`，不要并发写同一任务。

## 正式协议（预设，不依据结局选划分）

- Burgers ν=0.005，每个新池 800 个初值，输出整个时空解，使用主任务的 DeepONet（不是 C1 的空间快照网络）。Darcy β=0.01，每池 400 对渗透率/压力场，使用 FNO2D；从原始 HDF5 中排除默认实验 B 的 4000 个编号和 public 主实验默认训练/测试编号，再无放回划成五个互斥池。若剩余独立编号不足则报错。不需要 B 或 C1 的结果文件。
- 每任务 5 个池，10 个等容量客户端。先仅按输入构造随机、低频、高频、原始输入随机方向各 8 个划分，冻结全部池，然后计算完整输入 W1、解 bin W1 和完整解 W1。完整场的 W1 是客户端间等质量最优匹配的两两均值，归一化按实验 B；解 bin 来自池内 10 类解聚类。三项度量评估相同的 32 个划分，不按模型结果或距离差筛对。
- 3 个共同初始化（173、797、1741），每个初始化用于每个池、划分和抽样重复。10 客户全参与，batch 16，PyTorch Adam，用 MSE 和主实验首轮学习率 0.001，5 步内不衰减。每次客户端探测都恢复相同广播模型并创建空 Adam 状态；不是在主训练中途恢复动量。Darcy 的网络输入及目标用池内的均值和标准差归一化；几何在场上单独计算。
- 每个划分做 3 次小批次抽样。池、重复及客户端槽位确定五个批次的**本地位置**，不同划分/初始化复用这些位置；实际样本按各自客户端成员决定。每步批内无放回，不同步之间允许复用。正式每任务共 72,000 个客户端 Adam 步；Darcy 单步比 Burgers 更重。小规模 smoke 仍使用真实五步，但缩小数据、网络和重复数。

## 终点与输出

令 Δk 为第 k 个客户端五步后的参数减去广播参数，pk 为该客户端样本量权重。主终点是各 Δk 到其加权均值的**加权平均欧氏距离平方**（即更新方差，不除以能量）。FNO 复数权重的实部、虚部均计入。它衡量同一轮各客户端的更新是否分散，不是聚合模型移动了多远。原始表另有均值更新范数平方和总更新能量。

- `summary.json`：比较 `rho_input_w1`、`rho_solution_bin_w1`、`rho_full_solution_w1`（各距离与真实更新方差的 Spearman 排名相关）。看 `second_win_input_w1_vs_solution_bin_w1`：仅在输入与 bin 排序冲突且更新可判的比较对中，有多少支持第二种即 bin 距离。其余指标遵循同一命名。也记录一致对的正确率。
- `by_init.csv`：每个池、每个初始化的指标及比较对数，特别是 `n_decided_*`。距离差绝对值 ≤1e-4 记平局，更新方差差值 ≤两数绝对值最大值的 1e-6 记平局；分母为空则留空。Spearman 用原始值。
- `by_pool.csv`：先池内平均各初始化；summary 再对有定义的池等权平均。划分对共享数据，不是独立重复。解释结果时报告有效池数及各池方向，而非将每对当作独立样本。
- `partitions.csv`：在每个池、划分、初始化上先对重复的更新方差取平均，再用均值排序；另记录重复间 SD 和三种距离。`repeat_raw.csv` 保留每次实际更新的终点。`protocol.json` 与逐池检查点用于审计、复现和续跑。

若解距离排序较好，只能说明在这些初始化及进行五步 Adam 的协议下有诊断价值；不等价于“non-IID 最终误差更高”。

## 冻结划分对照：解值与空间导数

在**已有 C3 正式检查点**上运行独立 CPU 后处理，不需要重新运行 partition 或 probe：

```bash
python experiment_c3_spatial.py --task burgers
python experiment_c3_spatial.py --task darcy
```

默认读取 `results/experiment_c3/formal/<task>/` 的协议、划分、几何和各初始化的原始探测检查点（不能只保留汇总表）。独立写入 `results/experiment_c3_spatial/formal/<task>/`。需要迁移时可指定 `--c3-dir`、`--output-dir`（都是 **formal 的上级目录**）或 `--data-path data/public/PDEBench/2D_DarcyFlow_beta0.01_Train.hdf5`（仅 Darcy）。Burgers 按原协议再求一次解，Darcy 读取原 HDF5；核对样本和解哈希，绝不重训 Adam。已完成的池可续跑；若修改脚本或协议请用新输出目录。若已有 C3 smoke 检查点，可另加 `--smoke`。

对相同的客户端成员和更新方差做 2×2 对照：原始解值 vs 解值＋空间导数；完整场 W1 vs 十个 bin 的 W1（正式协议）。每个通道按池内不同样本间欧氏距离的均方根缩放，两个缩放通道分别乘以 1/√2 后拼接；Darcy 两个方向的导数共同构成一个通道。在新特征上计算完整场运输成本，并用原 C3 的 bin 数、K-means 种子和算法重拟合中心，按中心成本比较直方图。所有权重预先固定，不用更新方差调参。

- Burgers：在独立空间节点做周期中心差分，再补回重复端点以匹配原始值通道。`window=all` 含全部时刻，值基线直接复用 C3；`positive_time` 去掉 t=0，两个方法都重算距离。仅改变度量窗口，训练目标和更新方差仍是原 C3 的全轨迹结果。
- Darcy：沿降采样后的实际 x、y 坐标计算压力梯度，内部中心差分、两端单边二阶差分。仅有 `all`。梯度是解场的**空间导数**，不是损失对模型参数的梯度。
- 首看 `summary.csv` 的 `rho_value`、`rho_spatial` 和 `delta_rho`（新减旧），用 `resolution=full/bin` 分开解读。看 `rho_input` 和 `second_win_spatial_vs_input` 判断相对输入基线的表现；后者仅在新距离与输入排序冲突且真实更新可区分时计算，对应分母见 `by_init.csv` 的 `n_decided_spatial_vs_input`。分母为零时不填胜率。`by_pool.csv` 检查改善是否跨池一致；先在同一池、同一初始化配对，再池内平均，最终各池等权。`partition_distances.csv` 是不按初始化重复的逐划分几何。协议与逐池缓存保留以供审计。

该对照比较同一批冻结划分上的距离指标，不生成新的 Dirichlet 客户端，也不检验最终测试误差。用于正式确认时，应在冻结方法后另用独立样本池验证。

## 冻结划分对照：解值与空间导数

在**已有 C3 正式检查点**上运行独立 CPU 后处理，不需要重新运行 partition 或 probe：

```bash
python experiment_c3_spatial.py --task burgers
python experiment_c3_spatial.py --task darcy
```

默认读取 `results/experiment_c3/formal/<task>/` 的协议、划分、几何和各初始化的原始探测检查点（不能只保留汇总表）。独立写入 `results/experiment_c3_spatial/formal/<task>/`。需要迁移时可指定 `--c3-dir`、`--output-dir`（都是 **formal 的上级目录**）或 `--data-path data/public/PDEBench/2D_DarcyFlow_beta0.01_Train.hdf5`（仅 Darcy）。Burgers 按原协议再求一次解，Darcy 读取原 HDF5；核对样本和解哈希，绝不重训 Adam。已完成的池可续跑；若修改脚本或协议请用新输出目录。若已有 C3 smoke 检查点，可另加 `--smoke`。

对相同的客户端成员和更新方差做 2×2 对照：原始解值 vs 解值＋空间导数；完整场 W1 vs 十个 bin 的 W1（正式协议）。每个通道按池内不同样本间欧氏距离的均方根缩放，两个缩放通道分别乘以 1/√2 后拼接；Darcy 两个方向的导数共同构成一个通道。在新特征上计算完整场运输成本，并用原 C3 的 bin 数、K-means 种子和算法重拟合中心，按中心成本比较直方图。所有权重预先固定，不用更新方差调参。

- Burgers：在独立空间节点做周期中心差分，再补回重复端点以匹配原始值通道。`window=all` 含全部时刻，值基线直接复用 C3；`positive_time` 去掉 t=0，两个方法都重算距离。仅改变度量窗口，训练目标和更新方差仍是原 C3 的全轨迹结果。
- Darcy：沿降采样后的实际 x、y 坐标计算压力梯度，内部中心差分、两端单边二阶差分。仅有 `all`。梯度是解场的**空间导数**，不是损失对模型参数的梯度。
- 首看 `summary.csv` 的 `rho_value`、`rho_spatial` 和 `delta_rho`（新减旧），用 `resolution=full/bin` 分开解读。看 `rho_input` 和 `second_win_spatial_vs_input` 判断相对输入基线的表现；后者仅在新距离与输入排序冲突且真实更新可区分时计算，对应分母见 `by_init.csv` 的 `n_decided_spatial_vs_input`。分母为零时不填胜率。`by_pool.csv` 检查改善是否跨池一致；先在同一池、同一初始化配对，再池内平均，最终各池等权。`partition_distances.csv` 是不按初始化重复的逐划分几何。协议与逐池缓存保留以供审计。

该对照比较同一批冻结划分上的距离指标，不生成新的 Dirichlet 客户端，也不检验最终测试误差。用于正式确认时，应在冻结方法后另用独立样本池验证。
