"""Shot 04: the full descent. Run python -m sgd_vs_adam.storyboards.4."""

from argparse import ArgumentParser

from ..render import Camera, Renderer, export_video


DURATION = 5
START_STEP = 0
END_STEP = 32


def shot(renderer, t):
	step = START_STEP + (END_STEP - START_STEP) * t
	pan = t * t * (3 - 2 * t)
	camera = Camera(
		center = (0.4 - 0.4 * pan, 0, 4.3),
		azimuth = - 97 + 3 * pan,
		elevation = 60 + 12 * pan,
		scale = 11.65 - 0.55 * pan,
	)
	return renderer.render(step, camera)


if __name__ == "__main__":
	parser = ArgumentParser(description = __doc__)
	parser.add_argument("-o", "--output", default = "temp/shot-04.mp4", help = "New MP4 file")
	args = parser.parse_args()
	with Renderer() as renderer:
		export_video(lambda t: shot(renderer, t), args.output, duration = DURATION, fps = 60)
