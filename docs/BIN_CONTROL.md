# 输入分箱 vs 解分箱：谁能更准确控制目标场偏移？

在 Burgers ν=0.005 与 PDEBench Darcy β=0.01 上做独立比较。主指标是对预定完整响应场距离的控制误差，不是让 FedAvg 训练更差。脚本不依赖已有 C3 或双输入 Darcy 的结果。

## 运行

```bash
python experiment_bin_control.py --task burgers --stage geometry
python experiment_bin_control.py --task darcy --stage geometry
python experiment_bin_control.py --task burgers --stage probe --device cuda:0
python experiment_bin_control.py --task darcy --stage probe --device cuda:0
python experiment_bin_control.py --task burgers --stage train --device cuda:0
python experiment_bin_control.py --task darcy --stage train --device cuda:0
```

可先用 `--task burgers --smoke --stage all --device cpu`（Darcy 同理）。正式训练默认 1000 轮；想换轮数，从 geometry 起各阶段都加相同的 `--rounds` 并换 `--output-dir`。迁移 Darcy 文件则每次指定同一个 `--data-path`。输出在 `results/bin_control/{formal,smoke}/<task>/`；同一目录不要并发写。几何按池断点复用、训练按完整轨迹复用；几何或探测不自动启动长训。

## 配对与独立评估

- 每任务五个池，各含 160 个参考样本、400 个校准样本、400 个评估样本、100 个 FL 测试样本。Darcy 在本实验内的各池/子集使用互斥 HDF5 ID，不保证与历史研究的 ID 互斥。Burgers 使用新随机流。所有方法使用相同池、模型和随机种子。
- 用参考样本拟合 10 个 K-means 中心，其他样本仅做最近中心指派。比较原始输入、纯解值；Darcy 另有 2×2 局部渗透率谐均值输入（强调低渗透区域的粗尺度代理，不是精确上尺度或求解器）。解方案指派时使用评估池已有解标签；不是无标签部署实验。
- 比较同一**容量约束**分配器：对每个 bin 抽取 Dirichlet 客户端偏好，随机顺序逐样本无放回指派，概率正比于偏好乘剩余槽位。每客户端恰好 40 条；这不是原论文允许样本量变化的分配器。每个候选 α 为 10、1、0.1、0.01；每种方法在每个 α 各 3 次，复用相同随机预算。随机参照为均匀洗牌等量切分，不是 α=100。
- 单个划分的实现偏移 = 完整目标场 W1 − 同重复随机等容量参照的完整目标场 W1。逐样本使用原始完整场展平后的欧氏成本，并除以该池平均样本间距离；对 45 个客户端对分别做最优匹配再平均。它不是对 bin 直方图的 W1，也不是百分比。
- 在校准池根据各 α 的平均偏移，为预设目标 0.05、0.15、0.30 分别选最接近的 α；在评估池直接按已选 α 评价所有重复，不从中挑最佳。超过候选范围或多个目标选择相同 α 都照实记录。这是**允许各方法使用相同数量带标签校准数据**的比较；相同 α 的未经调参结果另存。随机参照仅用于扣除有限样本分布差异，不等于临床或实际部署阈值。

## 输出判读

1. `paired_summary.csv`：各池先对三个目标、三个分配重复的绝对偏差取均值，得到 MAE。再算“基线 MAE − 解分箱 MAE”，正数表示解分箱更接近目标。报告全部五个配对差，不把目标、重复或客户端对当独立样本。
2. `by_target.csv`：各档的实现偏移、偏差、跨池 SD、容差 ±0.05 内命中率。低 MAE 与小 SD 是不同结论；最低目标的容差包括零，不能单凭命中率断言覆盖。
3. `by_pool.csv`：逐池误差、从低目标到高目标的实际跨度、三档是否严格有序。`geometry.csv` 为选中 α 的逐目标原始记录；`alpha_sweep.csv` 包括全部预设 α、随机参照和完整输入/解 W1，适合直接检查相同 α 下的行为。
4. `probe.csv` 和 `train.csv`：每个目标的已选方法/α 只使用预先指定的第 0 次分配，并加共同随机参照；多个目标选同一 α 时复用同一轨迹。probe 测五步 Adam 参数更新方差；train 测 FedAvg 最终测试相对 L2。正式 batch 16、全参与、5 local steps、余弦学习率 0.001→0.0001。几何优势不自动意味着最终误差更高。
