# 七个主任务：验证选轮，独立测试

这是独立的正文实验入口；沿用原任务模型、样本量加权 FedAvg 和主实验的本地 Adam。
原 main.py、real_world_main.py、消融和已有结果保留；旧测试曲线不会被读取为验证曲线。

## 运行

在项目根目录、装有项目依赖的 FL 环境中运行。公开数据路径沿用 config/real_*.yaml。

```bash
python best_val_main.py --task all --dry-run
python best_val_main.py --task all --smoke --device cuda:0
python best_val_main.py --task all --device cuda:0
```

第三条也可拆成 `--task formal`、`--task public`，或指定一个任务：
`antiderivative`、`diffusion_reaction`、`burgers`、`darcy`、`shallow_water`、
`cfd_cylinder`、`openfwi`。PyCharm 的 Script path 选 best_val_main.py，Parameters 只填
例如 `--task darcy --device cuda:0`。不要同时启动写入同一任务目录的两个进程。

## 拆分协议

| 任务 | 训练 | 验证 | 测试 | 单位 |
|---|---:|---:|---:|---|
| Antiderivative、Diffusion–reaction（各自） | 1000 | 100 | 1000 | 独立输入函数及其解 |
| Burgers，ν=0.1 | 800 | 80 | 500 | 初始条件及其解 |
| Darcy，OpenFWI（各自） | 1800 | 200 | 500 | 介质样本/完整地震样本 |
| Shallow water | 720 | 80 | 200 | 完整轨迹，多时刻为同一目标 |
| Cylinder flow | 149 | 17 | 20 | 物理 case；实际窗口数见 split.json |

表中为正式配置，不是 smoke 数量。受控任务保持原训练/测试随机流，额外用
`seed_base + 70000 + seed` 生成验证样本。公开任务保持既有测试集，从原训练池按固定种子
1729 留出 10% 物理单位（向上取整）。Cylinder 同一 case 的所有窗口同属一份；
OpenFWI 配置中名含 val 的外部清单沿用原测试角色，新验证集从训练清单样本中取。
公共输入/目标的归一化统计量、所有 solution bins 均只在剩余训练集上拟合。
公开任务的新训练量小于旧实验，不能与旧结果直接相减解释成选轮效果。

## 选轮、计分与保存

正式运行每个任务 5 个种子 ×（分层 IID 与 α=10、1、0.1、0.01）。各条件训练满
1000 轮，每 20 轮在同一个验证集上评估聚合后模型，共 50 次；不选初始化。取全验证集的
相对 L2（整体残差平方和 / 整体真值平方和，再开方；公开任务还原物理单位）。
严格改善才替换，精确并列保留较早轮次。训练结束后才分别载入两份权重，在测试集评分。

- `results/best_val/main/<task>/seed_<seed>/<condition>/best_val.pt` 和 `last.pt`：
  可加载的全局模型权重、任务配置、轮次、验证分数及重建所需坐标或归一化参数。不含客户端优化器状态。
- 同目录 `result.json`：best_round、best_val_l2、逐检查点验证记录、客户端大小、
  best_val_test_l2 和 last_test_l2。**正文使用 best_val_test_l2，不使用 best_val_l2。**
- 任务级 `paired_summary.csv`：按 α 分别汇总 best_val、last 两种端点。paired_pp 为
  同种子 100 × (non-IID 测试误差 − IID 测试误差) 的均值；95% t 区间按种子计算。
- `protocol.json` 与 `split.json` 保存配置、拆分种子/索引及实际样本数。受控任务
  后者按种子保存，公开任务的拆分固定，按任务保存。

原命令重启可跳过已完成条件；未完整的单条轨迹从第 1 轮重训，不在某轮恢复优化器。
smoke 写入独立的 results/best_val/smoke，每轮评估，共两轮，不用于论文。
