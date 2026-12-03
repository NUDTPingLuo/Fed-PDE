# 实验 A：相同输入距离能否对应不同的解距离？

这是独立于 FedAvg 的解析机制实验，不调用训练器，不使用 Dirichlet，也不修改已有划分。它检验两件不同的事：完整解场是否遵循已知的频率衰减；仅保留十个 solution bins 后，这种差异还能保留多少。

## 运行（项目根目录，CPU）

```bash
python experiment_a.py --smoke
python experiment_a.py
```

默认写入 `results/experiment_a/smoke/` 或 `results/experiment_a/formal/`。已有非空运行目录不会被覆盖。同一台机器通常无需 GPU；Python 依赖只有 NumPy、SciPy 和项目已有的分箱模块。PyCharm 选 `experiment_a.py`，正式运行时 Parameters 留空。

可选的 bin 数敏感性对照（使用相同的频率、种子和基础函数，不覆盖主设置）：

```bash
python experiment_a.py --bins 20 --output-dir results/experiment_a/bins20
python experiment_a.py --bins 40 --output-dir results/experiment_a/bins40
python -m unittest discover -s tests -p test_experiment_a.py
```

## 设计与验收

算子为从 0 到 x 的积分，采用解析解标签，不使用其他实验中的数值积分误差作为信号。每个基础函数由 1 至 8 阶正余弦组成，独立系数从 [-1,1] 均匀抽样后除以基础频数的平方根。对 k=2、4、8，各构造如下四种输入：

$$
f(x)=f_0(x)+a s_1\cos(2\pi x)+a s_k\cos(2\pi kx),\quad (s_1,s_k)\in\{-1,+1\}^2.
$$

默认 a=1，在 [0,1) 上取 256 个等距网格点。对**完全相同**的样本池做两种二客户端划分：分别按低频或高频项的符号分组。每个客户端都保留所有基础函数，每个基础函数各有两条轨迹。两个划分不代表两个训练集。每个 seed 有互不复用的 96/24/48 个训练、验证、测试基础函数，每档对应 384/96/192 条轨迹。三档共享背景函数，不能当作独立 seed。

用展平场欧氏距离除以网格点数的平方根作为传输代价，使用完整样本做等质量最优匹配。两边的经验分布是彼此平移：按同一基础函数和相同另一项符号匹配可以达到平移长度，而均值向量之差给出相同的下界。因此输入端两种距离都是 √2 a。积分后，按频率 j 的符号分组给出的完整解 W1 为 √2 a/(2πj)，所以低频分组距离除以高频分组距离等于 k。代码逐 seed、逐 split、逐 k 验证原始输入、解析解场、物理输入基线这三个恒等式；不要求 K-means 精确恢复倍数。

## 六种方法

| 名称 | 使用的信息和用途 |
|---|---|
| raw_input | 输入场距离；两种分组理论上打平 |
| full_solution | 完整解场距离；定量真值 |
| physics_input | 只读取输入，用已知 Fourier 积分响应及 u(0)=0 重建积分场；是解析强基线，不是通用学习方法 |
| input_bins | 在训练输入上做 K-means，用输入中心距离运输客户端直方图 |
| solution_bins | 同一 K-means 实现，改用已有训练解标签；在未见基础函数上分配最近中心，再计算 bin W1 |
| shuffled_solution_bins | 保留中心与各 bin 总数，在当前评估池上打乱**样本归属**。两种客户端划分共享同一次置乱；默认做 20 次 |

每个 seed、每个 k 在训练基础函数上拟合两本独立码本（输入/输出），同一档的两种划分共用相应码本。避免将三档合并训练时频率 1 被人为过度代表。验证和测试不参与拟合。训练归一化后的中心和距离会被还原，保证同一空间内的完整场与 bin W1 具有相同单位。

## 如何读输出

- `distances.csv`：每个 seed、split、频率、方法的两个 W1；置乱方法另带重复编号。不可定义的距离比留空，不把零分母替换成很大的数。
- `summary.csv`：默认先筛 `split=test`。每项先在同一 seed 内汇总技术重复，再等权平均 seed。优先同时报告排序和大小：`mean_rank_correct` 是低频分组 W1 严格更大的比例；`mean_contrast_error` 是有界对比度 (D1−Dk)/(D1+Dk) 相对理论 (k−1)/(k+1) 的平均绝对偏差（两距离全零时对比度记零）。`mean_relative_w1_error` 是两档 W1 相对完整解真值的平均绝对相对误差，仅对解单位的方法报告。输入方法可通过无量纲的对比度与真值比较。不要把均值之比当作逐种子的平均比。
- `mean_high_frequency_collapsed`：高频分组的量化距离近零的比例（容差为低频理论解距离的 1e−11）。此时即使排序正确，也不能说恢复了 k 倍。有限 bin 可能压平小信号；随机分箱也可能偶然排对。
- `metadata.json`：协议版本、全部运行参数、NumPy/SciPy 版本及单位约定。

频率档数、bin 数、数据量若要通过验证集选择，应先确定规则，再用全新基础函数种子确认；本实验本身不做参数选择。这里的结果说明物理衰减与量化保真度，不直接预测 FedAvg 更新或最终误差。
