# QEvasion 与 QNLI 文本对分类及目标域标注数据效率

深圳大学自然语言处理期末课程项目（2026–2027 学年第一学期）。研究包括回答清晰度三分类、跨场景二分类迁移和目标域标注预算实验。

## 实验结果

| QEvasion 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| 多数类 | 0.6688 | 0.2672 |
| TF-IDF + LR | 0.5325 | 0.4211 |
| 冻结 MiniLM + LR | 0.4838 | 0.4179 |
| MiniLM + 6 项文本特征 | 0.5390 | 0.4651 |

QNLI 固定 1000 条评估集上，源模型直接迁移 Macro-F1 为 0.3404，3000 条目标标注样本适配后为 0.5337。完整符合条件的 QNLI 训练池 104717 条，10%、30%、100% 的 TF-IDF 平均 Macro-F1 分别为 0.5738、0.5971、0.6050。10% 和 30% 使用三次分层嵌套抽样，100% 为独立于抽样顺序的单次全量训练。此外在共同 3000 条训练池比较 TF-IDF 和冻结 MiniLM。

![Learning curves](figures/learning_curves.png)

## 运行

建议 Python 3.10 和 CPU PyTorch。依赖见 requirements.txt。以下命令从仓库根目录执行，模型权重和数据版本固定在代码和 config.json 中。

```bash
python -m pip install -r requirements.txt
python download_data.py
python qevasion_transfer.py --cache . --output reproduced_baseline
python data_efficiency.py --cache . --output reproduced_efficiency
python paired_analysis.py --cache . --results results
```

也可跳过 download_data.py，在联网环境由 datasets 和 transformers 自动下载。预训练编码器冻结；实验实际在 Windows CPU 上运行。源任务官方测试集保持 308 条，剔除共享采访 URL、完全重复回答、冲突标签及训练侧重复样本后保留 2787 条。QNLI 测试来自官方 validation 的固定分层抽样，所有扩展对照使用同一 1000 条测试数据。

## 文件说明

- qevasion_transfer.py：统一字段适配、数据清理、基线、迁移及原始图表。
- data_efficiency.py：完整 QNLI 标签预算和 3000 条匹配训练池的对照，保存每轮指标、混淆矩阵和逐样本概率。
- paired_analysis.py：按采访 URL 或规范化问题进行 2000 次配对组 Bootstrap，结果保存在 results/paired_bootstrap.json。
- config.json：版本、种子、训练参数和原始 Parquet 文件校验值。
- results/baseline：原任务及迁移结果、预测概率和复现检验。
- results/efficiency：21 次训练的结果、预测、汇总、固定验证 ID。
- figures：类别分布、长度分布、混淆矩阵和学习曲线。

数据集和模型权重通过官方发布方获取。为便于核验，由样本序号/官方 idx、gold、prediction、概率构成公开预测表。请遵守数据集发布许可。

## 参考资料

- Thomas et al., 2024, I Never Said That. [论文](https://aclanthology.org/2024.findings-emnlp.300/) · [QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion)
- Wang et al., 2018, GLUE. [论文](https://aclanthology.org/W18-5446/) · [QNLI](https://huggingface.co/datasets/nyu-mll/glue/viewer/qnli)
- [MiniLM checkpoint](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2)
