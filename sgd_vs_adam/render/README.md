# SGD vs Adam 渲染器

## 用 Python 编排镜头

在项目根目录运行。首次使用时，若还没有双优化器数据，可用以下命令生成 `data/craters_compare.npz`。该命令会覆盖同名文件。

```powershell
python -m experiments.analytic craters --compare --balls 20
```

默认依次检查 `data/craters_compare.npz` 和 `data/craters.npz`，选择第一个优化器名称恰好为 SGD 和 Adam 的文件。显式指定路径时只使用该文件。脚本中用 `with` 复用同一场景。

默认绘制 21 条等间隔的损失等高线。顶部红、蓝数字分别是 SGD 和 Adam 的组内平均损失。第二行显示已完成的整数步数和数据集总步数。小数步的损失由相邻记录线性插值。使用 `Renderer(hud = False)` 隐藏文字，使用 `Renderer(contours = False)` 隐藏等高线，两个参数可同时设置。

```python
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from sgd_vs_adam.render import Camera, Renderer, export_video

Path("temp").mkdir(exist_ok = True)
with Renderer(size = (540, 960), trail = 2.5) as renderer:
	ball = renderer.names.index("Adam")

	def scene(t):
		step = 20 * t ** 2
		point = renderer.position(ball, step)
		camera = Camera(center = point, azimuth = - 90 + 30 * t, elevation = 55, scale = 5)
		image = Image.fromarray(renderer.render(step, camera))
		x, y = renderer.project(point)
		ImageDraw.Draw(image).text((x + 25, y), f"Adam {renderer.loss(ball, step):.3f}")
		return image

	scene(0.5).save("temp/middle.png")
	export_video(lambda t: np.asarray(scene(t)), "videos/follow.mp4", duration = 4, fps = 30)
```

| 接口 | 约定 |
| --- | --- |
| `Renderer(file, size, trail, radius)` | 除文件外均用关键字传参。尺寸为宽、高，默认 1080×1920。拖尾按 step 计，0 关闭。半径用世界坐标单位，默认取网格包围盒对角线的 1% |
| `renderer.render(step, camera)` | 返回独立的 RGB 数组，形状为 (高, 宽, 3)，类型为 uint8。step 在 0 到 `renderer.last_step` 之间，支持小数、跳转和倒放 |
| `renderer.position(ball, step)` | 球心世界坐标，包含贴合曲面的高度偏移。ball 是从 0 开始的轨迹索引，与 `renderer.names` 对应 |
| `renderer.loss(ball, step)` | 读取原始损失，小数步在相邻记录间线性插值 |
| `renderer.mean_loss(name, step)` | 返回指定优化器（`"SGD"` 或 `"Adam"`）的组内平均损失，支持小数步 |
| `renderer.project(point)` | 使用最近一次渲染的相机。左上为原点，向右、向下为正，返回浮点像素坐标，不检查遮挡或裁切 |
| `export_video(scene, output, duration = ..., fps = ...)` | 按顺序调用 scene(t)，t 从 0 到 1，包含两端。帧数取时长乘帧率向上取整，至少两帧。宽高须为偶数，文件已存在时拒绝覆盖 |

运行 `python -m sgd_vs_adam.main` 可导出 `videos/race.mp4`。示例见 [race.py](../scenes/race.py)，前 80% 时间减速跟拍，剩余时间锁定 step 并继续旋转镜头。

## 命令行与匀速片段

命令行与 Python 接口使用相同的数据选择规则，使用与 player 相同的 PyVista 环境。预览时按空格播放或暂停，按 R 从选定区间的起点重播。

```powershell
python -m sgd_vs_adam.render --start 0 --end 60 --speed 10
```

`--speed` 表示每秒推进的步数，默认 20。区间包含首尾，默认播放全部轨迹。预览窗口默认 540×960。导出需要 FFmpeg，默认 1080×1920、30 fps，可用 `--size 720 1280 --fps 60` 调整。输出文件必须是新文件。

```powershell
python -m sgd_vs_adam.render --start 0 --end 60 --speed 10 --camera 0 -102 54 14 0 0 4.1 --camera 1 -90 74 11 0 0 4.1 -o videos/intro.mp4
```

每个 `--camera` 依次给出片段时间比例（0 到 1）、方位角、仰角、正交视野半高、观察中心 x、y、z。角度以度为单位，方位角 0 从负 Y 轴看向中心。视野半高越小，画面越近。单个关键帧固定机位，多个关键帧按时间递增排列，段间平滑缓入缓出。首尾关键帧之外保持最近的机位。

也可以传入自定义函数。下面用 6 秒播放第 10 到 70 步，同时匀速环绕并推近。

```python
from sgd_vs_adam.render import render


def camera(t):
	return - 102 + 12 * t, 65, 14 - 3 * t, 0, 0, 4.1


render(start = 10, end = 70, speed = 10, camera = camera)
```

轨迹按 Craters 的规则网格插值贴合地形，拖尾保留最近 2.5 步。多个球重合时会相互遮挡。
