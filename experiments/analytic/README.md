# 解析地形实验

在项目根目录运行。用 `python -m experiments.analytic --help` 查看当前可用的地形。

```powershell
python -m experiments.analytic sine_bowl
python -m player data/sine_bowl.npz

python -m experiments.analytic rosenbrock --compare --balls 50
python -m player data/rosenbrock_compare.npz

python -m experiments.analytic.plot himmelblau
python -m experiments.analytic.optimize rastrigin
```

## 生成轨迹

`--balls` 指每种优化器的起点数。首个起点由地形指定，其余起点使用固定随机种子 42 生成。

- 普通模式默认从 12 个起点运行 SGD，输出到 `data/<地形名>.npz`。用 `--balls 1` 只生成一条轨迹。
- `--compare` 默认使用 1 个起点，输出到 `data/<地形名>_compare.npz`。6 种优化器共用同一组起点，因此 `--compare --balls 50` 会生成 300 条轨迹。

两种模式分别保存，重复生成同一地形、同一模式会覆盖对应文件。播放操作和文件格式见[播放器说明](../../player/README.md)。

## 优化器与地形参数

对比模式使用 SGD、Momentum、Nesterov、Adam、Adagrad 和 RMSprop。Momentum 和 Nesterov 的动量系数为 0.95。

| 地形 | 首个起点 | 迭代次数 | 默认学习率 |
|---|---|---:|---:|
| sine_bowl | (3, 4) | 100 | 0.04 |
| rosenbrock | (-0.4, 0.22) | 2000 | 0.008 |
| himmelblau | (-0.3, 0.2) | 500 | 0.05 |
| rastrigin | (1.53, -1.48) | 500 | 0.001 |

Rastrigin 的损失函数乘以 0.02，以减少波峰对后排轨迹的遮挡。SGD、Momentum 和 Nesterov 的学习率相应提高到 0.05，其余优化器保持 0.001。

Himmelblau 的损失函数乘以 0.01。SGD 使用默认学习率，Momentum 和 Nesterov 使用 0.03，Adam 使用 0.02，Adagrad 使用 0.3，RMSprop 使用 0.01。

Rosenbrock 使用谷壁系数为 5 的变体，损失乘以 0.125。起点沿抛物线 `y = x²` 分布。默认视角下，近侧网格只采样到 `y = x² + 0.15`，必要时扩展以覆盖轨迹。Adam、Adagrad 和 RMSprop 的学习率分别为 0.01、0.035 和 0.0035。

## 新增地形

在 `landscapes/` 下添加一个 Python 文件，文件名即命令行地形名。例如 `bowl.py` 可以写成：

```python
EXTENT = 5
START = (3, 4)
LR = 0.04
STEPS = 100


def loss(x, y):
	return x ** 2 + y ** 2
```

`loss` 对 PyTorch 张量逐元素计算，返回同形状的可微损失。默认网格两轴范围均为 `[-EXTENT, EXTENT]`，生成时会扩展到覆盖全部轨迹。

需要自定义采样时，可参考 `rosenbrock.py` 中的 `sample(rng, count)` 和 `grid(trajectory)`。静态绘图会传入 `trajectory = None`。`LR_OVERRIDES` 可按优化器名称指定学习率。
