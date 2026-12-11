# 图 2 → 图 3：等容量、输入匹配的 Burgers 配对训练

**问题**：同一批训练样本在等容量客户端之间重新分配，在归一化输入 Wasserstein 距离接近时，响应距离不同的两种划分，是否也有不同的本地更新和最终预测误差？

本实验保留图 2 的低黏性 Burgers（\(\nu=0.005\)）、10 个客户端、每客户端 40 条样本和等容量 Dirichlet 分配器。训练沿用图 3 的 DeepONet、FedAvg、Adam、每轮 5 步、1,000 轮、每 20 轮评估一次验证集。**图 3 主 Burgers 的黏性为 0.1，不应把本实验当作图 3 原 Burgers 结果的直接复跑。**

每个主种子单独生成互不用于彼此选择的参考集（160）、训练集（400）、验证集（80）和测试集（500）。参考集拟合输入和解两套十分类簇；训练集上的每个原始输入始终与其真实数值解成对保留。2 种表示 × 13 个 α × 16 次随机分配，共 416 个候选划分/池。Low/High 是同池内按完整响应距离排序的配对臂，不代表两个预先固定的 α，也不是输入分箱与解分箱的胜负比较。

对所有客户端对，计算等质量经验分布的精确 \(W_1\)（完整样本上的最优指派），地面距离为完整场向量欧氏距离，除以同池全体样本对平均距离。每对入选划分须满足：

- 两个划分的平均输入 \(W_1\) 差不超过 0.01；
- 将各自 45 个输入 \(W_1\) 排序后，两条剖面的逐项绝对差均值不超过 0.03；
- High 减 Low 的平均完整响应 \(W_1\) 至少 0.05。在前两项合格的配对中选取完整响应距离差最大的一对。同池随机参考扣除后，两臂的响应偏移差仍是同一个值。

在训练前保存所有入选索引、候选距离、阈值、数据与源码指纹。**默认五个主种子必须全部通过才开放 probe/train**，不得根据训练结果重选划分或跳过种子。若失败，报告失败几何检查；增加候选预算须用新目录并报告设计改变。匹配的是选定的输入距离统计量，不等于两臂输入分布完全相同；同一次重划分仍可能改变其他输入结构，因此结果只作为受控条件下的证据。

## 运行

从项目根目录执行，以下是 WSL 的 conda 环境 `FL`。同一输出目录请勿同时启动多个相同阶段；不要混用 Windows/WSL 或不同依赖版本生成的冻结划分（严格数据指纹可能不一致）。

```bash
# 可选，完整链路测试（小数据、单种子、两轮，不用于论文）。
conda run --no-capture-output -n FL python -B experiment_fig2_fig3_bridge.py --stage all --smoke --device cpu

# 正式：从划分几何到探针及训练。默认输出 results/fig2_fig3_bridge/formal。
conda run --no-capture-output -n FL python -B experiment_fig2_fig3_bridge.py --stage partition
conda run --no-capture-output -n FL python -B experiment_fig2_fig3_bridge.py --stage probe --device cuda
conda run --no-capture-output -n FL python -B experiment_fig2_fig3_bridge.py --stage train --device cuda
```

没有 GPU 时用 `--device cpu`；如果已经激活 FL，可直接运行 `python -B ...`。自定义 `--output-dir` 时所有阶段传同一路径；搜索选项只传给 partition 或 all。训练可重跑同一命令，已完整完成的种子会跳过，未完整完成的种子从头训练两臂。

## 看结果

- `geometry_audit.csv` / `geometry_arms.csv`：先核对配对是否达标。后者的 `response_shift` 是相对于同池随机等容量分配的完整响应 \(W_1\) 偏移，不是训练误差。
- `probe_pairs.csv` / `probe_summary.csv`：从同一初始化出发的五步 Adam 参数更新方差。每个池 3 套配对批次位置，先对池内探针差值取平均，再以池为重复单位。
- `training_pairs.csv` / `training_summary.csv`：主指标是两臂各自按验证集选中的模型，在同一测试集上的相对 \(L_2\) 误差差（High − Low，百分点），并给出对五个配对差值的点态 95% Student-t 区间。正值表示 High 更差。末轮只作描述，保存于 `training_pairs.csv`；每臂 `best_val.pt`、`last.pt` 分开保存。

若更新分歧增大但测试误差差在零附近，仍是有用结果：在这组受控划分中，响应差异关联到局部优化，但预测代价未得到明确证据。若两者都没有明确差异，不以筛选种子或修改主指标来追求正结果。
