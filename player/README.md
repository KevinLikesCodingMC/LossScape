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

## LossScape NPZ 格式

每个 `.npz` 文件保存一个静态损失曲面和一组等长轨迹。以下四个数组必填，其他字段会被忽略。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `x` | `(M, N)` | 网格顶点的横坐标 |
| `y` | `(M, N)` | 网格顶点的纵坐标 |
| `z` | `(M, N)` | 对应顶点的损失值 |
| `trajectory` | `(B, T, 3)` | 球数、每球采样数、坐标三元组 `(x, y, loss)` |

- 数组使用整数或浮点数，所有值均须有限。推荐 `float32` 或 `float64`。
- 三个网格数组形状相同，行数和列数均至少为 2。同一索引对应一个顶点，相邻行列决定网格连接关系。
- B 和 T 均至少为 1。`trajectory[b, 0]` 是第 b 个球的初始状态，之后每个采样点表示一次更新后的状态。12 个球各执行 100 次更新得到 `(12, 101, 3)`。
- 单球也使用长度为 1 的轨迹列表，形状为 `(1, T, 3)`。播放器读取旧格式 `(T, 3)` 时自动补上首维。
- 轨迹与曲面共用坐标系和损失单位。轨迹点无需落在网格顶点上，播放器直接使用第三列作为高度。

## 用 NumPy 导出

```python
import numpy as np

x, y = np.meshgrid(np.linspace(- 2, 2, 81), np.linspace(- 1, 1, 41))
z = x ** 2 + y ** 2
t = 0.95 ** np.arange(101)
trajectory = [np.column_stack((t, t, 2 * t ** 2))]
np.savez("bowl.npz", x = x, y = y, z = z, trajectory = trajectory)
```

运行 `python -m player bowl.npz` 即可播放这个例子。
