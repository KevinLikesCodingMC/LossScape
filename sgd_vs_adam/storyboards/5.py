"""Shot 05: local minima and the final basin. Run python -m sgd_vs_adam.storyboards.5."""

from argparse import ArgumentParser
from dataclasses import dataclass

from ..render import Camera, Renderer, export_video


DURATION = 10
START_STEP = 25
END_STEP = 120


@dataclass(frozen = True)
class PanelCamera(Camera):
	offset: float = 0

	def apply(self, plotter, distance):
		super().apply(plotter, distance)
		plotter.camera.SetWindowCenter(0, self.offset)


def shot(renderer, t):
	# Give the approach more screen time than the small final oscillations.
	progress = 0.45 * t + 0.55 * t ** 3
	step = START_STEP + (END_STEP - START_STEP) * progress
	pan = t * t * (3 - 2 * t)
	top = PanelCamera(
		center = (1.85, - 0.55, 4.35),
		azimuth = - 44 + 12 * pan,
		elevation = 72 - 8 * pan,
		scale = 5.85 - 0.25 * pan,
		offset = - 0.4,
	)
	bottom = PanelCamera(
		center = (- 5.6 - 0.4 * pan, 0, 0.55),
		azimuth = - 98 + 14 * pan,
		elevation = 59 - 18 * pan,
		scale = 9.6 - 5.8 * pan,
		offset = 0.45,
	)
	# Each half keeps its original HUD placement in the full portrait frame.
	camera = renderer.plotter.camera
	previous = camera.GetWindowCenter()
	try:
		image = renderer.render(step, top)
		middle = len(image) // 2
		image[middle:] = renderer.render(step, bottom)[middle:]
	finally:
		camera.SetWindowCenter(*previous)
	line = max(1, round(image.shape[1] / 540))
	image[middle - line:middle + line] = (142, 173, 191)
	return image


if __name__ == "__main__":
	parser = ArgumentParser(description = __doc__)
	parser.add_argument("-o", "--output", default = "temp/shot-05.mp4", help = "New MP4 file")
	args = parser.parse_args()
	with Renderer() as renderer:
		export_video(lambda t: shot(renderer, t), args.output, duration = DURATION, fps = 60)
