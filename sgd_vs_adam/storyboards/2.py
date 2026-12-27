"""Shot 02: a low tracking shot. Run python -m sgd_vs_adam.storyboards.2."""

from argparse import ArgumentParser

from ..render import Camera, Renderer, export_video


DURATION = 5
STEPS_PER_SECOND = 4 / 3
# Shot 01 ramps up for 0.6 seconds, covering half the usual distance.
START_STEP = (5 - 0.6 / 2) * STEPS_PER_SECOND


class SideCamera(Camera):
	def apply(self, plotter, distance):
		super().apply(plotter, distance)
		plotter.camera.Roll(15)


def shot(renderer, t):
	step = START_STEP + DURATION * t * STEPS_PER_SECOND
	# Let the runners lead before the camera catches up.
	pan = t * t * (2 - t)
	camera = SideCamera(
		center = (1.85 - 1.25 * pan, 0, 5.65 - 0.95 * pan),
		azimuth = - 164 - 4 * pan,
		elevation = 21 + 2 * pan,
		scale = 6.2 - 0.4 * pan,
	)
	return renderer.render(step, camera)


if __name__ == "__main__":
	parser = ArgumentParser(description = __doc__)
	parser.add_argument("-o", "--output", default = "temp/shot-02.mp4", help = "New MP4 file")
	args = parser.parse_args()
	with Renderer() as renderer:
		export_video(lambda t: shot(renderer, t), args.output, duration = DURATION, fps = 60)
