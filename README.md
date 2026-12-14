# 表格边线会改变手写数字的识别结果吗？

深度学习课程设计，2026 年秋季。实验在同一张手写数字的笔画区域外生成两种边线，检查移动边线会不会改变十分类预测。本包包含实验源码、折外预测、训练日志、图表和结果查看页。

## 不安装软件，先看两个样本

解压整个文件夹，用浏览器打开 `results/samples.html`，可以离线切换三个种子下的 1,797 张图像。页面读取随文件保存的真实预测，没有在线服务，也不会重新训练模型。

- 选择种子 7 和样本 12。在左边加线，固定偏置模型预测 2。把线挪到右侧，它改判为 1，置信度 98.2%。逐轮随机模型两次均预测 2。
- 点击“稳定错例 5”。这个数字的真实标签为 5，两个模型对两个版本都预测 9。这个例子说明只统计换边改判率会漏掉什么。
- 点击“下一个基线改判样本”可循环查看固定偏置模型对同一字形给出不同答案的情形。切换种子后，同一张图的预测可能变化。

## 复现实验

在此文件夹内打开终端。运行环境为 Python 3.12.16 和 CPU。建议使用 Python 3.12 的独立环境。第一次安装依赖需要访问软件包仓库，数据已包含在 scikit-learn 中，训练无需额外下载。

在 Windows PowerShell 中可以依次执行以下命令。随后可在命令里用 `.\.venv\Scripts\python.exe` 代替 `python`，无需修改系统的脚本权限。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest check
.\.venv\Scripts\python.exe experiment.py --out reproduced
.\.venv\Scripts\python.exe audit.py --out reproduced
.\.venv\Scripts\python.exe figures.py --out reproduced
.\.venv\Scripts\python.exe inspect_samples.py --out reproduced
```

在 macOS 或 Linux 中执行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest check
python experiment.py --out reproduced
python audit.py --out reproduced
python figures.py --out reproduced
python inspect_samples.py --out reproduced
```

上述命令写入 `reproduced`，原结果保留在 `results`。如果只想核查随包数据，运行 `python audit.py`。快速演示用 `python experiment.py --quick`，再运行 `python audit.py --out quick_results`。快速模式仅训练种子 7 下的 15 个模型，无法估计种子间标准差，相关列留空。完整训练包含 120 个模型。本次 CPU 单线程训练约 99 秒，其他设备耗时可能不同。不同数学库可能引入少量浮点差异。

## 代码和报告如何对应

| 文件 | 作用 |
|---|---|
| `experiment.py` | 读取原始图像、分层划分、生成边线、训练网络、逐张预测和汇总 |
| `audit.py` | 核查数据划分、像素、训练轮数、预测与统计表，计算错例和复核效果 |
| `check.py` | 测试边线位置、采样规则及五类预测转移的计数 |
| `figures.py` | 重画报告中的三幅图，缺少中文字体时使用英文标签 |
| `inspect_samples.py` | 从逐样本预测与手写图像生成离线查看页 |
| `results/config.json` | 版本、划分种子、训练种子、类别数量和数据摘要 |
| `results/training.csv` | 每次训练每轮的损失和边线实际同向比例，全程去线组不计算此比例 |
| `results/predictions.csv` | 图 1 和第 4 节的逐样本预测，原始索引从 0 开始 |
| `results/summary.csv` | 图 2 与表 2 的数据，单位为百分数 |
| `results/folds.csv`、`results/seeds.csv` | 各折与各训练种子的分项结果 |
| `results/digits.csv`、`results/confusion_reverse.csv` | 图 3 分类别指标和基线反向混淆矩阵，矩阵行是真值，列是预测 |
| `results/pairs.csv` | 表 3 的五类转移计数，报告选种子 7 |
| `results/review.csv` | 表 4 的复核结果。选 fixed98，按环境和规则分别对三个种子求平均 |
| `results/figures/` | 报告所用的三张高清图片 |

## 实验细节

1. 把 8×8 图像除以 16，再分别在左右各补一列 0。亮线列的 8 个值全为 1，图示采用深色笔迹、浅色底。十个类别的原标签不变。把偶数左线、奇数右线称为同向，反过来称为反向。这里的同向只是人工指定的对应关系。
2. 先对原始图像执行分层五折交叉验证，再为每折生成带线输入。每个种子下，每张图恰有一组折外预测。五折的数据量略有不同，先按原图汇总，不把同一图的左右版本当作独立样本。三个种子使用相同分折，报告中的标准差是三个种子结果的样本标准差。
3. `fixed50/75/90/95/98/100` 分别表示同向概率为 50%、75%、90%、95%、98%、100% 的固定分配。各档在同一折与种子下共用随机数，仅改变概率阈值。固定偏置主组为 `fixed98`，实际同向比例约 97.97%。`resample` 每轮重新随机选择边线，`clean` 训练与测试全程去线。`mask_test` 复用固定偏置模型，在预测前擦线。因此 9 种输出策略只需要 8 种训练设置。
4. `pred_m` 和 `pred_r` 分别为同向、反向预测，`confidence` 表示最大类别概率，`true_prob` 表示给真值类别的概率。预测时模型只看到像素。真值用于构造训练偏置及事后归类，不传入分类器的预测接口。
5. 按是否命中真值分别计算同向和反向准确率。原环境期望准确率 `mix98 = 0.98 × match + 0.02 × reverse`，等概率准确率 `uniform = (match + reverse) / 2`。这两个指标按同一组配对预测直接加权，并非随机重抽测试集。`flip` 为左右预测不同的比例，`both` 为两侧都正确的比例。`parity_follow` 记录反向测试时输出奇偶性与真值相反的比例。
6. 表 4 的换边规则选中两侧答案不同的输入。低置信度规则按原图预测中的最大概率从小到大排列，选相同数量，平分时保持原顺序。等概率测试把两侧各当一次输入，在此仅用来度量复核工作量。送审不代表已纠正错误。复核比较没有模拟人工准确率，也没有将额外推理成本折算成费用。

## 数据、方法与许可

- E. Alpaydin 和 C. Kaynak，1998，[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，UCI Machine Learning Repository，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本实验通过 [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 读取官方测试子集，重新划分、归一化并生成模拟边线。例图及查看页的像素来自该数据集。
- R. Geirhos 等，[Shortcut Learning in Deep Neural Networks](https://doi.org/10.1038/s42256-020-00257-z)，2020。研究问题参考其中的捷径学习概念。
- M. Arjovsky 等，[Invariant Risk Minimization](https://arxiv.org/abs/1907.02893)，第 5.2 节。本文借鉴 Colored MNIST 控制虚假相关的实验思路，保留十个类别，未实现 IRM 训练目标。
- 神经网络及优化器直接调用 [scikit-learn MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)。每次 partial_fit 更新一轮，外部控制数据顺序和边线。配对评估、复核统计及可视化见本包脚本。
