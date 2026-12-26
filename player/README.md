# LossScape Player

在项目根目录运行以下命令。已有数据时可跳过第一行。

```powershell
python -m experiments.sine_bowl.generate
python -m player data/sine_bowl.npz
```

空格播放或暂停，R 从头重播。所有球按相同步号同步播放，多球时显示平均损失。

默认使用正交投影，初始俯角约 40°。Z 轴保持朝上，俯仰角限制在 ±89°。

| 操作 | 效果 |
| --- | --- |
| 左键拖动 | 绕固定中心旋转，默认使用曲面包围盒中心，按下位置不影响旋转 |
| 中键拖动 | 平移画面，保留旋转中心 |
| 滚轮 | 以鼠标指向的曲面点为中心缩放 |
| F | 将鼠标指向的曲面点居中，并设为新的旋转中心 |
| P | 切换正交与透视投影 |
| Home | 恢复默认视角和正交投影 |

Sine Bowl 默认生成 12 个球，可用 `python -m experiments.sine_bowl.generate --balls 1` 改为单球。重新生成会覆盖同一个数据文件。首球从 (3, 4) 出发，其余起点由固定随机种子 42 生成。

要对比优化器，在项目根目录运行以下命令。对比结果单独保存，不会覆盖默认数据。

```powershell
python -m experiments.sine_bowl.generate --compare
python -m player data/sine_bowl_compare.npz
```

对比模式下，SGD、Momentum、Nesterov、Adam、Adagrad 和 RMSprop 共用同一组起点，以学习率 0.04 各更新 100 步。Momentum 和 Nesterov 的动量系数为 0.95。

`--balls` 指每种优化器的起点数。`--compare` 默认只用 (3, 4) 一个起点。运行 `python -m experiments.sine_bowl.generate --compare --balls 50` 会生成 300 个球并覆盖同一个对比文件。每个起点的 6 个球最初重叠，按空格播放即可观察轨迹。

## LossScape NPZ 格式

每个 `.npz` 文件保存一个静态损失曲面和一组等长轨迹。`x`、`y`、`z` 和 `trajectory` 必填，`names` 可选。播放器忽略其余字段。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `x` | `(M, N)` | 网格顶点的横坐标 |
| `y` | `(M, N)` | 网格顶点的纵坐标 |
| `z` | `(M, N)` | 对应顶点的损失值 |
| `trajectory` | `(B, T, 3)` | 球数、每球采样数、坐标三元组 `(x, y, loss)` |
| `names` | `(B,)` | 可选的字符串数组，按轨迹顺序给出每个球的名称 |

- 四个必填数组使用整数或浮点数，所有值均须有限。推荐 `float32` 或 `float64`。
- 三个网格数组形状相同，行数和列数均至少为 2。同一索引对应一个顶点，相邻行列决定网格连接关系。
- B 和 T 均至少为 1。`trajectory[b, 0]` 是第 b 个球的初始状态，之后每个采样点表示一次更新后的状态。12 个球各执行 100 次更新得到 `(12, 101, 3)`。
- 单球也使用长度为 1 的轨迹列表，形状为 `(1, T, 3)`。播放器读取旧格式 `(T, 3)` 时自动补上首维。
- 轨迹与曲面共用坐标系和损失单位。轨迹点无需落在网格顶点上，播放器直接使用第三列作为高度。
- 提供形状为 `(B,)` 的 `names` 时，同名的球和轨迹共用一种颜色，在右上角图例中只显示一次。颜色按名称首次出现的顺序分配，每 6 种循环一次。省略 `names` 或形状不符时，所有球均为橙色，轨迹均为浅蓝色，不显示图例。

## 用 NumPy 导出

```python
import numpy as np

x, y = np.meshgrid(np.linspace(- 2, 2, 81), np.linspace(- 1, 1, 41))
z = x ** 2 + y ** 2
t = 0.95 ** np.arange(101)
trajectory = [
	np.column_stack((t, t, 2 * t ** 2)),
	np.column_stack((- 2 * t, t, 5 * t ** 2)),
]
np.savez("bowl.npz", x = x, y = y, z = z, trajectory = trajectory, names = ["A", "B"])
```

运行 `python -m player bowl.npz` 即可看到 A、B 两个球分别从 (1, 1) 和 (-2, 1) 向原点移动。
