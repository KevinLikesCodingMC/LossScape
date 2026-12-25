from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from . import load
from .camera import setup_camera


def play(x, y, z, paths):
	grid = pv.StructuredGrid(x, y, z)
	plotter = pv.Plotter(title = "LossScape Player")
	plotter.set_background("#14243D", top = "#080D19")
	colors = ["#27235C", "#254E91", "#168AAD", "#52C7B8", "#B8E8D8"]
	surface = plotter.add_mesh(
		grid, scalars = grid.points[:, 2], show_scalar_bar = False,
		cmap = LinearSegmentedColormap.from_list("surface", colors),
		smooth_shading = True, ambient = 0.48, diffuse = 0.65, specular = 0.04,
	)
	radius = grid.length * 0.009
	sphere = pv.Sphere(radius = radius)
	balls = [
		plotter.add_mesh(sphere, name = f"ball-{i}", color = "#FF754C",
			ambient = 0.4, diffuse = 0.7, specular = 0.6, specular_power = 32, smooth_shading = True)
		for i in range(len(paths))
	]

	setup_camera(plotter, surface)
	plotter.add_text("Space  Play/Pause    R  Replay    F  Focus    P  Projection    Home  Reset", position = "lower_left",
		font_size = 11, color = "#E2E8F0")

	step = 0
	last = paths.shape[1] - 1
	playing = False

	def draw():
		positions = paths[:, step]
		for ball, point in zip(balls, positions):
			ball.position = point
		if step:
			n = step + 1
			points = paths[:, :n].reshape(- 1, 3) + [0, 0, radius / 4]
			# One independent polyline per ball.
			indices = np.arange(len(points)).reshape(len(balls), n)
			lines = np.column_stack((np.full(len(balls), n), indices))
			line = pv.PolyData(points, lines = lines.ravel())
			plotter.add_mesh(line, name = "trail", color = "#A6D4DF", line_width = 3,
				opacity = 0.75, lighting = False, reset_camera = False)
		else:
			plotter.remove_actor("trail", reset_camera = False)
		state = "Playing" if playing else "Finished" if step == last else "Paused"
		label = "Loss" if len(balls) == 1 else "Mean loss"
		plotter.add_text(f"{state}    Step {step}/{last}    {label} {positions[:, 2].mean():.4f}",
			name = "status", font_size = 13, color = "#E2E8F0")
		plotter.render()

	def replay():
		nonlocal step, playing
		step = 0
		playing = last > 0
		draw()

	def toggle():
		nonlocal playing
		if step == last:
			return replay()
		playing = not playing
		draw()

	def advance(*args):
		nonlocal step, playing
		if playing and step < last:
			step += 1
			playing = step < last
			draw()

	draw()
	plotter.add_key_event("space", toggle)
	plotter.add_key_event("r", replay)
	plotter.add_key_event("R", replay)
	plotter.iren.add_observer("TimerEvent", advance)
	plotter.iren.initialize()
	plotter.iren.create_timer(50)
	plotter.show()


if __name__ == "__main__":
	parser = ArgumentParser(prog = "python -m player", description = "LossScape Player")
	parser.add_argument("file", type = Path, help = "LossScape NPZ file")
	args = parser.parse_args()
	if not args.file.is_file():
		parser.error(f"File not found: {args.file}")
	if args.file.suffix.lower() != ".npz":
		parser.error("Expected a .npz file")
	try:
		scene = load(args.file)
	except (OSError, ValueError, EOFError) as error:
		parser.error(str(error))
	play(*scene)
