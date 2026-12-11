# Fig. 3a 补充对照：同一分箱规则、同一 α

该实验保留原桥接实验的低黏性 Burgers（ν=0.005）、五个样本池和训练设置。区别是每池只从原候选集合的 **输入分箱、α=0.1** 单元取 16 个候选，因此 Low 和 High 使用相同的参考分箱、Dirichlet 浓度和客户端容量。它是**同池稳健性对照**，不是五个新的独立重复。

正式配置使用五个种子 0、1、42、999、2026。每池参考集 160 条、共享训练集 400 条（10 客户端 × 40 条）、验证集 80 条、测试集 500 条。两组使用相同初始化、采样位置随机数流、模型和训练预算。匹配条件沿用原实验：完整输入场归一化 W₁ 的平均距离差 ≤0.01，排序后的 45 个客户端对距离的平均绝对差 ≤0.03，完整响应场平均 W₁ 的 High−Low 差 ≥0.05。每池在合格配对中冻结响应间隔最大的一对，匹配只读取参考与训练数据。保留候选记录、入选索引、两组距离剖面及数据与源码指纹。五池必须全部通过才允许探针或训练。

## PyCharm 运行

在 **Run → Edit Configurations** 新建 Python 配置，脚本为项目根目录的 `experiment_fig3_fixed_alpha_bridge.py`，工作目录选项目根目录，解释器选上次桥接实验使用的环境。下列参数分别运行：

|顺序|Parameters|
|---|---|
|可选冒烟（两轮 CPU）|`--stage all --smoke --device cpu`|
|1. 冻结划分|`--stage partition`|
|2. 五步更新探针|`--stage probe --device cuda`|
|3. 完整训练|`--stage train --device cuda`|

也可在 PyCharm Terminal 中、激活原实验环境后执行：

```bash
python -B experiment_fig3_fixed_alpha_bridge.py --stage partition
python -B experiment_fig3_fixed_alpha_bridge.py --stage probe --device cuda
python -B experiment_fig3_fixed_alpha_bridge.py --stage train --device cuda
```

如果没有 CUDA，可用 `--device cpu`。等待第一步打印 `Frozen qualifying pairs: 5/5` 再继续。冒烟和正式输出分目录；所有阶段用相同解释器和输出路径，不混用 Windows、WSL 或不同依赖版本的冻结产物。

## 输出及分析口径

默认写入 `results/fig3_fixed_alpha_bridge/formal/`；不会覆盖 `results/fig2_fig3_bridge/`。训练沿用每轮五步 Adam、1,000 轮和每 20 轮评估验证集，分别保存 `best_val.pt` 和 `last.pt`。某个种子两臂都完成后，重跑可复用该种子的训练结果。

- `geometry_audit.csv`：逐池匹配是否过关、输入均值及剖面差、响应差。`geometry_arms.csv` 记录两臂距离与候选 ID。
- `probe_pairs.csv`、`probe_summary.csv`：High−Low 五步更新方差。同池三个配对探针先平均；区间以五个池为重复单位。
- `training_pairs.csv`、`training_summary.csv`：两臂各自验证选轮、同池同测试集评分。主指标是 High−Low 的 `best_val` 测试相对 L₂ 误差（百分点），末轮为辅助。

不要把这个对照与原桥接实验合并成 `n=10`。固定分箱和 α 后，响应距离差通常较原配对小；如果训练差异变弱，不能仅据此断定原差异源于分箱方式。输入 W₁ 匹配也不等同于完整输入分布相同。
