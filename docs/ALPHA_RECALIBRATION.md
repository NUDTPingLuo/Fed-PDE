# 输入分箱 vs 解分箱：加密 α 校准复验

只做划分，不跑 probe、FedAvg 或 1,000 轮训练。在项目根目录、原 FL 环境运行：

```bash
python experiment_alpha_recalibration.py --task burgers --smoke
python experiment_alpha_recalibration.py --task darcy --smoke
python experiment_alpha_recalibration.py --task burgers
python experiment_alpha_recalibration.py --task darcy
```

无需 CUDA。Darcy 使用 real_darcy.yaml 指定的 PDEBench β=0.01 文件，可用 `--data-path /absolute/path/to/2D_DarcyFlow_beta0.01_Train.hdf5` 覆盖；Burgers 黏性为 0.005。每个任务独立，可只运行其中之一。默认不读取、覆盖或删除上次的结果目录。

## 设计

- 正式实验为 5 个池（种子 0、1、42、999、2026）；固定原实验每池 160 个参考样本，校准与评估各换成 400 个新样本。10 个 bins、10 个客户端、各 40 个样本，每个候选做 3 次分配。Darcy 正式校准/评估使用旧确定性排列中原实验 5300 条之后的 4000 条，池间无重复；这里的“新”是相对于原 bin_control 实验。Burgers 使用独立生成种子命名空间，分别求解各池。smoke 目录、规模与正式结果隔离。
- 比较原始输入、解分箱；Darcy 增加原有粗尺度渗透率代理。每种方法有相同搜索预算。**粗网格与细网格自身的预算不同**：粗网格只允许 [10, 1, 0.1, 0.01]，细网格在相同范围内取 13 个等对数间距候选（相邻相差 0.25 个 log10 单位）。一次扫描产生全部候选，四个公共 α 复用同一划分和评分，没有独立重抽。
- 指标是完整解场的归一化客户端间平均经验 W₁ 减同重复的随机等量划分 W₁。按校准重复的平均偏移为每个目标选最近 α，平局优先较大的 α；落盘冻结后在评估池计分，不再调参。目标 0.05、0.15、0.30；容差 ±0.05。
- 主指标是逐池 MAE（对三个目标与三次重复的九个绝对误差取平均）。高档命中率和三档严格递增率是辅助指标；命中率按分配重复统计，配对区间的独立单位是池。

## 输出和续跑

`results/alpha_recalibration/{formal,smoke}/{burgers,darcy}/`：

1. `paired_summary.csv`：优先看 dense13/input 减 dense13/solution 的配对 MAE，以及各方法 coarse4 减 dense13。**正值表示后者偏差更小**。报告池数、正差池数和配对 Student-t 95% 区间；smoke 单池无区间。
2. `by_target.csv`、`by_pool.csv`：分别查看各目标的实际偏移、命中率和各池的 MAE、严格分档、实际使用的不同 α 个数。`by_target_raw.csv` 保留所选 α 和重复级得分。
3. `protocol.json` 与逐种子 calibration/evaluation JSON 保留协议、数据身份、校准选择及扫描记录。完全相同的命令可接着运行，重新校验样本、复用已完成的种子阶段并重建汇总；协议、输入或源代码变化时使用新的 `--output-dir`。

应比较**本次新池上**的 coarse4 与 dense13，不要将旧池 coarse4 和新池 dense13 的差直接归因于网格加密。
