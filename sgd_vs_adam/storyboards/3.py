"""Shot 03: crossing paths in a crater. Run python -m sgd_vs_adam.storyboards.3."""

from argparse import ArgumentParser

import numpy as np

from ..render import Camera, Renderer, export_video


DURATION = 5
START_STEP = 9
END_STEP = 19


def focus_crater(renderer):
	# Keep the full HUD averages. Show arrivals and crossings, not stationary clusters.
	steps = np.linspace(START_STEP, END_STEP, 81)
	xy = renderer._positions(renderer.paths, steps)[..., :2]
	distance = np.linalg.norm(xy - (- 0.34, 0.9), axis = 2)
	visible = (distance.min(axis = 1) < 0.45) & (distance.max(axis = 1) > 0.65)
	for ball, show in zip(renderer._balls, visible):
		ball.visibility = bool(show)
	for mask, mesh in renderer._trails:
		lines = mesh.lines.reshape(mask.sum(), - 1)
		mesh.lines = lines[visible[mask]].ravel()


def shot(renderer, t):
	step = START_STEP + (END_STEP - START_STEP) * t
	pan = t * t * (3 - 2 * t)
	camera = Camera(
		center = (0.75 - 1.55 * pan, 0.85 - 0.2 * pan, 3.65 - 0.8 * pan),
		azimuth = - 92 + 8 * pan,
		elevation = 53 + 14 * pan,
		scale = 4.1 - 0.75 * pan,
	)
	return renderer.render(step, camera)


if __name__ == "__main__":
	parser = ArgumentParser(description = __doc__)
	parser.add_argument("-o", "--output", default = "temp/shot-03.mp4", help = "New MP4 file")
	args = parser.parse_args()
	with Renderer(radius = 0.12, trail = 1.6) as renderer:
		focus_crater(renderer)
		export_video(lambda t: shot(renderer, t), args.output, duration = DURATION, fps = 60)
