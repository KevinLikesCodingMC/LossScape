from dataclasses import dataclass

import numpy as np


@dataclass(frozen = True)
class Camera:
	center: tuple[float, float, float] = (0, 0, 4.1)
	azimuth: float = - 90
	elevation: float = 60
	scale: float = 14

	def __post_init__(self):
		center = np.asarray(self.center, dtype = float)
		if center.shape != (3,) or not np.isfinite(center).all():
			raise ValueError("Expected a finite camera center (x, y, z)")
		object.__setattr__(self, "center", tuple(center))
		if not np.isfinite([self.azimuth, self.elevation, self.scale]).all() or abs(self.elevation) >= 90 or self.scale <= 0:
			raise ValueError("Expected finite angles, elevation within (-90, 90) and positive scale")

	def apply(self, plotter, distance):
		r, h = np.deg2rad([self.azimuth, self.elevation])
		direction = np.array([np.sin(r) * np.cos(h), - np.cos(r) * np.cos(h), np.sin(h)])
		plotter.camera_position = [self.center + distance * direction, self.center, (0, 0, 1)]
		plotter.camera.parallel_projection = True
		plotter.camera.parallel_scale = self.scale
		plotter.reset_camera_clipping_range()


def camera_curve(*keys):
	"""Interpolate (time, azimuth, elevation, scale, x, y, z) keyframes."""
	keys = np.asarray(keys, dtype = float)
	if keys.ndim != 2 or keys.shape[1] != 7 or not np.isfinite(keys).all():
		raise ValueError("Expected finite camera keys (t, azimuth, elevation, scale, x, y, z)")
	times = keys[:, 0]
	if times[0] < 0 or times[- 1] > 1 or np.any(np.diff(times) <= 0):
		raise ValueError("Camera times must increase within [0, 1]")
	if np.any(abs(keys[:, 2]) >= 90) or np.any(keys[:, 3] <= 0):
		raise ValueError("Use elevation within (-90, 90) and positive scale")

	def sample(t):
		i = np.searchsorted(times, t)
		if i == 0 or i == len(keys):
			return keys[0 if i == 0 else - 1, 1:].copy()
		u = (t - times[i - 1]) / (times[i] - times[i - 1])
		u = u ** 2 * (3 - 2 * u)
		return (1 - u) * keys[i - 1, 1:] + u * keys[i, 1:]

	return sample


DEFAULT_CAMERA = camera_curve(
	(0, - 102, 54, 14, 0, 0, 4.1),
	(1, - 90, 74, 11, 0, 0, 4.1),
)
