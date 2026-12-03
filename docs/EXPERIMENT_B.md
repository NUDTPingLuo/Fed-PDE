# 实验 B：解空间几何能否预测未见划分的梯度分歧？

实验 A 给出解析反例。B 不按解分箱挑选 Low/High，也不拟合最终测试误差：它检验在非线性 Burgers 和二维 Darcy 上，已知输入距离及分箱计数偏斜后，再提供解 bin 的距离，能否提高对**初始化时客户端梯度分歧**的预测精度。两个任务独立拟合、独立评价，不将任务内留出称为跨方程迁移。

## 顺序

从项目根目录，在安装项目依赖、PyTorch 和 h5py 的 FL 环境运行：

```bash
python experiment_b.py --task burgers --smoke --stage all --device cpu
python experiment_b.py --task burgers --stage partition
python experiment_b.py --task burgers --stage probe --device cuda:0
python experiment_b.py --task burgers --stage evaluate
python experiment_b.py --task darcy --stage all --device cuda:0
```

Darcy 也可拆成同样三个阶段；HDF5 路径非默认时，在各阶段使用相同的 `--data-path`。结果位于 `results/experiment_b/{smoke,formal}/{burgers,darcy}/`。完整池自动跳过，中断时仅重做未完成的池。协议、受跟踪源码或配置有变化时用新的 `--output-dir`，勿让两个进程写同一任务目录。

## 划分、测量和留出

- 固定 10 个等容量客户端，正式版每池 48 个无放回划分（随机、低频方向、高频方向、原始输入随机方向各 12 个），同池始终使用相同样本。方向带预设的不同排序噪声。频带以离散频率半径的非零中位数切分，保留相位；不是按 PDE 解的频谱划分，也不对应某个 Dirichlet α。
- 每个任务 10 个池，前 5 个拟合，后 5 个留出。Burgers（ν=0.005，DeepONet）每池独立生成 800 个初始条件；Darcy（β=0.01，FNO2D）从同一数据文件按固定置乱取互不重叠的 400 例/池，共 4000 例。不同池使用不同模型初始化，同池各划分共享初始化。这里的 Darcy 样本量不是主实验的 2000 例/池。
- 先冻结**所有池**的样本归属、输入距离和匹配对，然后才求 Burgers 解或读 Darcy 压力。额外配对只在同池低/高频族内，根据原始输入 W1 差值不超过 0.02 贪心无复用匹配；不要求解距离拉开，没有合格对时留空，不影响主比较。
- 每池在已冻结的输入上分别建立输入和解码本（10 bins）；后者用该池已有解标签计算评估特征，不读取梯度。对每个划分，测同一模型、相同损失下全部本地样本的平均 MSE 梯度。指标为客户端梯度相对全局梯度的加权均方偏差，除以客户端梯度加权均方范数，无量纲。这里不做 1000 轮 FedAvg，也不使用测试集误差。
- 预测器均使用固定惩罚的岭回归（截距不惩罚，特征标准化仅用拟合池）。对照依次为常数、原始/两频带/输入 bin 距离、再加解 bin 平均两两 TV 与平均归一化熵、再加解 bin W1。两个辅助模型分别用打乱质心对应的 W1 或完整解场 W1 替换最后一个特征。完整场 W1 采用全体等容量客户端两两最优匹配，除以池内样本两两距离均值；bin W1 采用工程原有的归一化质心代价。频带距离分别按频带归一化。

## 读结果

- `summary.json`：主指标 `mean_gain` = 在留出池上“输入 + 计数偏斜”的 MAE 减去“再加解 bin W1”的 MAE，然后各池等权平均。正数是改善；同时看 `positive_pools`，不要把 240 个留出划分当成 240 次独立重复。
- `heldout_by_pool.csv`：各留出池内每个模型的 MAE 和 Spearman，以及合格匹配对数量和两种主模型对梯度差值的预测 MAE。预测恒定或没有配对时相应项留空。
- `heldout_predictions.csv`、`measurements.csv`：留出逐划分预测，以及所有池的特征和实测梯度分歧。`pool_*_freeze.json` 保存每个客户端的样本索引，`pool_*_probe.json` 保存测量，`protocol.json` 保存配置。

若完整解场有增益而分箱没有，应检查量化损失；若真实和打乱的质心效果接近，则缺少“实际 bin 间距离产生额外价值”的证据。若增益只出现在一种任务，按任务报告，不将其推广为普适结论。冒烟结果只用来检查流程。
