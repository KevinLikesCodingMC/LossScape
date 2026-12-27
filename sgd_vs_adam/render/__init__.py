"""Scriptable SGD vs Adam rendering and interactive clip preview."""

from math import isfinite
from time import perf_counter

from .camera import Camera, DEFAULT_CAMERA, camera_curve
from .renderer import Renderer
from .video import export_video


def _preview(plotter, frame, duration, fps):
	elapsed = 0
	started = None

	def toggle():
		nonlocal elapsed, started
		if started is None:
			if elapsed >= duration:
				elapsed = 0
			started = perf_counter() - elapsed
		else:
			started = None

	def replay():
		nonlocal started
		started = perf_counter()
		frame(0)

	def tick(*args):
		nonlocal elapsed, started
		if started is not None:
			elapsed = min(duration, perf_counter() - started)
			if elapsed >= duration:
				started = None
			frame(elapsed / duration)

	frame(0)
	plotter.add_key_event("space", toggle)
	plotter.add_key_event("r", replay)
	plotter.iren.add_observer("TimerEvent", tick)
	plotter.iren.initialize()
	plotter.iren.create_timer(max(1, round(1000 / fps)))
	plotter.show()


def render(file = None, *, speed = 20, start = 0, end = None,
		camera = DEFAULT_CAMERA, fps = 30, size = None, output = None):
	"""Preview or export a constant-speed clip. Camera can be a pose or a function of t."""
	if not isfinite(speed) or speed <= 0 or not isfinite(fps) or fps <= 0:
		raise ValueError("Speed and fps must be positive and finite")
	size = size or ((540, 960) if output is None else (1080, 1920))
	with Renderer(file, size = size, off_screen = output is not None) as renderer:
		if end is None:
			end = renderer.last_step
		if not 0 <= start < end <= renderer.last_step:
			raise ValueError(f"Expected 0 <= start < end <= {renderer.last_step}")
		duration = (end - start) / speed
		draw = renderer.draw if output is None else renderer.render

		def frame(t):
			pose = camera(t) if callable(camera) else camera
			return draw(start + (end - start) * t, pose)

		if output is None:
			return _preview(renderer.plotter, frame, duration, fps)
		return export_video(frame, output, duration = duration, fps = fps)
