# 双输入 Darcy：输入尺度与压力响应的交叉对照

独立合成任务，不读取 PDEBench，不改 public Darcy 或 C3。两个输入为渗透率 a 和源项 f，输出为压力 p。单位正方形、零 Dirichlet 压力边界、正渗透率，使用面系数谐均值的保守五点格式和稀疏直接求解器。

$$
-\nabla\cdot(a\nabla p)=f,\qquad \mathcal S(ca,cf)=\mathcal S(a,f),\quad c>0 .
$$

这是压力等价，不是通量等价。基础样本包括随机的光滑正渗透率和带位置、宽度扰动的局部源。五个源项族由源中心位置预设，不按解或训练结果选划分。

## 运行（项目根目录、FL 环境）

```bash
python experiment_dual_darcy.py --smoke --stage all --device cpu
python experiment_dual_darcy.py --stage geometry
python experiment_dual_darcy.py --stage probe --device cuda:0
python experiment_dual_darcy.py --stage train --device cuda:0
```

也可用 `python experiment_dual_darcy.py --stage all --device cuda:0` 一次执行正式三阶段。probe、train 均只依赖 geometry。PyCharm 的 Script path 选择 `experiment_dual_darcy.py`，Parameters 只填例如 `--stage probe --device cuda:0`。短程预算示例：

```bash
python experiment_dual_darcy.py --stage all --device cuda:0 --rounds 100 --output-dir results/dual_input_darcy_r100
```

每个输出根目录对应一个协议。正式和 smoke 分开，重启时复用已完成并校验的种子/组；中断的单组训练从头开始。不要对同一目录并发运行。训练按组而非按轮报告进度。

## 四组如何配对

正式每种子有 200 个基础训练问题（5 族各 40），50 个独立基础测试问题（每族 10）。先以独立随机流产生基础训练/测试组，再分别生成尺度 0.5 和 2 的变体；**400 条训练记录、100 条测试记录不代表 400/100 个独立物理解**。每个变体都重新数值求解。四组共用同一训练及测试池。10 个客户端每人 40 条，每条记录在一个划分内只出现一次；成对客户端持有相同基础编号、不同尺度的记录。

| 组 | 每个客户端的基础源项族 | 每个客户端的尺度 |
|---|---|---|
| A | 每人每族 8 条 | 族内两种尺度各半 |
| B | 与 A 相同的基础编号及本地位置 | 成对客户端一个全低，一个全高 |
| C | 每人一个族 | 两种尺度各半 |
| D | 与 C 相同的基础编号及本地位置 | 成对客户端一个全低，一个全高 |

A 是分层平衡参照，不是所有客户端都持有完全相同的压力样本。这里不用 Dirichlet α，目的是独立控制两个因素。C/D 施加源项族偏移，实际压力偏移由几何数据检验。

## 阶段和指标

- **geometry**：原始双通道输入、将两通道同除以该样本平均渗透率后的规范化输入、完整压力、十个压力 bins。前两者分别按训练池统一校准通道单位；前三种距离以池内样本间平均距离归一化底层成本，再计算 45 对客户端的平均经验 W1。bin 距离复用项目的训练压力 K-means 与质心运输成本。比较同一指标对 A/B/C/D 的排序，不比较不同指标的绝对值。
- **近似等价检查**：在独立基础测试组，将高尺度输入改为 (ca, cf + εr)，对 ε=0、0.05、0.2 求解，与低尺度未扰动压力比较。r 为空间形状固定、离散范数匹配原始 f 的扰动。输出压力变化和改 bin 比例；小扰动可以不改变 bin。这批扰动不混入联邦训练的测试误差。
- **probe**：FNO2D，32×32，宽 32、12 个频率模式、4 层。每种子的四组共享广播初值、本地抽样位置，空 Adam 状态，batch 16、5 步、学习率 0.001；记录样本量加权的更新方差，包含复参数实部和虚部。网络只使用原始双输入经训练池统一标准化后的数值；规范化输入距离是强对照，不是另一种网络。
- **train**：模型和配对初始化同上；FedAvg 全参与、按样本量聚合，客户端 Adam 状态跨轮保留；余弦 0.001→0.0001、5 步、1000 轮。测试误差为原始压力单位下的全测试集相对 L2，即总平方误差除以总目标平方范数再开根。5 个种子为 0、1、42、999、2026，共 20 条完整训练轨迹。

## 先看哪些结果

结果位于 `results/dual_input_darcy/formal/`；smoke 单独放在 `smoke/`。

1. `equivalence.csv`：ε=0 的最大相对压力差应仅有数值误差。每种子的 `frozen.json` 含各客户端的族、尺度及 bin 计数，以及数据哈希。
2. `geometry_paired.csv`：B−A、D−C 检查只改变尺度的影响；C−A、D−B 检查源项族偏移；**B−C** 检查是否发生排序反转，例如原始输入距离差为正、压力距离差为负。反转不是运行后续阶段的筛选条件。
3. 对照 `probe_paired.csv` 的 `update_variance` 和 `train_paired.csv` 的 `test_relative_l2`。正差表示前组数值更大。即便 B 与 A 的压力组成相同，模型更新也可以不同。
4. 各阶段 `<stage>.csv` 是逐种子、逐组结果，`<stage>_contrasts.csv` 是先配对再跨种子的均差和描述性 95% Student-t 区间（未作多重比较校正）。smoke 只有一个种子，区间留空。独立重复单位不是客户端、输入变体或客户端对。
