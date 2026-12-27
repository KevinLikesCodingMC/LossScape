"""Shot 01: the starting line. Run python -m sgd_vs_adam.storyboards.1."""

from argparse import ArgumentParser

from ..render import Camera, Renderer, export_video


DURATION = 5


def shot(renderer, t):
	# Ease into the first update, then follow the descent at constant speed.
	seconds = DURATION * t
	ramp = 0.6
	elapsed = seconds ** 2 / (2 * ramp) if seconds < ramp else seconds - ramp / 2
	step = elapsed * 4 / 3
	# Follow the front runners more closely as they approach the footer.
	pan = t * t * (3 - 2 * t) + 2.5 * t ** 3
	camera = Camera(
		center = (4.85 - 0.28 * pan, 0, 6.8 - 0.22 * pan),
		azimuth = - 102,
		elevation = 54,
		scale = 5.4 - 0.22 * t + 0.85 * t ** 3,
	)
	return renderer.render(step, camera)


if __name__ == "__main__":
	parser = ArgumentParser(description = __doc__)
	parser.add_argument("-o", "--output", default = "temp/shot-01.mp4", help = "New MP4 file")
	args = parser.parse_args()
	with Renderer() as renderer:
		export_video(lambda t: shot(renderer, t), args.output, duration = DURATION, fps = 60)
