from numbers import Integral
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from player import load
from .camera import Camera


COLORS = {"SGD": "#FF534D", "Adam": "#42B5FF"}
PROJECT_URL = "https://github.com/KevinLikesCodingMC/LossScape"


def _read_names(path):
	with np.load(path) as data:
		return data.get("names", np.array([]))


def _default_data(directory = Path("data")):
	for filename in ("craters_compare.npz", "craters.npz"):
		path = directory / filename
		if path.is_file():
			names = _read_names(path)
			if names.ndim == 1 and set(names) == set(COLORS):
				return path, names
	raise FileNotFoundError("Generate SGD and Adam trajectories with: "
		"python -m experiments.analytic craters --compare --balls 20")


def _interpolate(values, step):
	k = int(step)
	u = step - k
	return (1 - u) * float(values[k]) + u * float(values[int(np.ceil(step))])


class Renderer:
	"""Reusable Craters scene. Ball indices follow the NPZ trajectory order."""

	def __init__(self, file = None, *, size = (1080, 1920), trail = 2.5,
			radius = None, off_screen = True, hud = True, contours = True):
		file, names = _default_data() if file is None else (file, _read_names(file))
		x, y, z, self.paths = load(file)
		if names.shape != (len(self.paths),) or set(names) != set(COLORS):
			raise ValueError("Expected SGD and Adam trajectories with names")
		self.names = tuple(names.tolist())
		self._means = {name: self.paths[names == name, :, 2].mean(axis = 0, dtype = float) for name in COLORS}
		self.last_step = self.paths.shape[1] - 1
		self.x, self.y, self.z = x[0], y[:, 0], z
		if not (np.all(x == self.x) and np.all(y == self.y[:, None])
				and np.all(np.diff(self.x) > 0) and np.all(np.diff(self.y) > 0)):
			raise ValueError("Expected an increasing rectangular xy grid")
		if len(size) != 2 or any(not isinstance(n, Integral) or n <= 0 for n in size):
			raise ValueError("Expected positive integer width and height")
		grid = pv.StructuredGrid(x, y, z)
		self.radius = grid.length * 0.01 if radius is None else radius
		self.trail = trail
		if not np.isfinite([self.radius, trail]).all() or self.radius <= 0 or trail < 0:
			raise ValueError("Expected positive radius and non-negative trail")
		self._distance = grid.length * 3
		self._ready = False
		self.plotter = pv.Plotter(off_screen = off_screen, window_size = size, title = "SGD vs Adam")
		try:
			self._build(grid, names, contours)
			self._labels = {}
			if hud:
				self._build_hud()
		except Exception:
			self.close()
			raise

	def _build(self, grid, names, contours):
		p = self.plotter
		p.set_background("#14243D", top = "#080D19")
		cmap = LinearSegmentedColormap.from_list("terrain", ["#211E41", "#2A365A", "#245467", "#448B84", "#99D1AA"])
		p.add_mesh(grid, scalars = grid.points[:, 2], cmap = cmap, show_scalar_bar = False,
			smooth_shading = True, ambient = 0.48, diffuse = 0.65)
		if contours and self.z.max() > self.z.min():
			grid["loss"] = grid.points[:, 2]
			levels = np.linspace(self.z.min(), self.z.max(), 23)[1:- 1]
			lines = grid.contour(levels, scalars = "loss")
			lines.points[:, 2] += grid.length * 0.0006
			p.add_mesh(lines, color = "#C5F8FF", opacity = 0.32, lighting = False,
				line_width = max(1, min(p.window_size) / 540))
		sphere = pv.Sphere(radius = self.radius)
		self._balls = [p.add_mesh(sphere, name = f"ball-{i}", color = COLORS[name],
			ambient = 0.4, specular = 0.6, smooth_shading = True) for i, name in enumerate(names)]
		self._trails = []
		self._samples = max(2, int(np.ceil(min(self.trail, self.last_step) * 10)) + 1)
		if self.trail:
			for name, color in COLORS.items():
				mask = names == name
				indices = np.arange(mask.sum() * self._samples).reshape(- 1, self._samples)
				lines = np.column_stack((np.full(len(indices), self._samples), indices))
				mesh = pv.PolyData(np.zeros((indices.size, 3)), lines = lines.ravel())
				p.add_mesh(mesh, color = color, line_width = 3, opacity = 0.7, lighting = False)
				self._trails.append((mask, mesh))

	def _build_hud(self):
		width, height = self.plotter.window_size
		unit = min(width, height)
		size = max(5, round(unit / 43))
		top = 1 - 0.12 * unit / height
		for i, (name, color) in enumerate(COLORS.items()):
			self._labels[name] = self.plotter.add_text(name, position = (0.055 + i * 0.47, top),
				viewport = True, font_size = size, color = color, shadow = True)
		self._step_label = self.plotter.add_text("Step", position = (0.055, top - 0.082 * unit / height),
			viewport = True, font_size = size, color = "#E2E8F0", shadow = True)
		footer = self.plotter.add_text(PROJECT_URL, position = (0.5, 0.06 * unit / height),
			viewport = True, font_size = max(1, round(unit / 64)), color = "#CBD5E1", shadow = True)
		footer.GetTextProperty().SetJustificationToCentered()

	def _check(self, step, ball = None):
		if not 0 <= step <= self.last_step:
			raise ValueError(f"Expected step within [0, {self.last_step}]")
		if ball is not None and (not isinstance(ball, Integral) or not 0 <= ball < len(self.names)):
			raise IndexError(f"Expected ball within [0, {len(self.names) - 1}]")

	def _positions(self, paths, t):
		# Interpolate xy first, then sample the terrain so balls follow crater rims.
		k = t.astype(int)
		xy = paths[:, k, :2] + (paths[:, np.ceil(t).astype(int), :2] - paths[:, k, :2]) * (t - k)[None, :, None]
		u = np.interp(xy[..., 0], self.x, np.arange(len(self.x)))
		v = np.interp(xy[..., 1], self.y, np.arange(len(self.y)))
		i = np.minimum(u.astype(int), len(self.x) - 2)
		j = np.minimum(v.astype(int), len(self.y) - 2)
		u, v = u - i, v - j
		z = self.z
		low = (1 - u) * z[j, i] + u * z[j, i + 1]
		high = (1 - u) * z[j + 1, i] + u * z[j + 1, i + 1]
		return np.dstack((xy, (1 - v) * low + v * high + self.radius / 3))

	def position(self, ball, step):
		"""World position of the rendered sphere center, including its surface offset."""
		self._check(step, ball)
		return self._positions(self.paths[[ball]], np.array([step]))[0, 0]

	def loss(self, ball, step):
		"""Recorded loss, linearly interpolated between integer updates."""
		self._check(step, ball)
		return _interpolate(self.paths[ball, :, 2], step)

	def mean_loss(self, name, step):
		"""Mean recorded loss for one optimizer at a fractional step."""
		self._check(step)
		return _interpolate(self._means[name], step)

	def project(self, point):
		"""Pixel coordinates from the top left of the most recently drawn frame."""
		if not self._ready:
			raise RuntimeError("Draw a frame before projecting points")
		renderer = self.plotter.renderer
		renderer.SetWorldPoint(*point, 1)
		renderer.WorldToDisplay()
		x, y, _ = renderer.GetDisplayPoint()
		return x, self.plotter.window_size[1] - y

	def draw(self, step, camera = Camera()):
		self._check(step)
		if not isinstance(camera, Camera):
			azimuth, elevation, scale, *center = camera
			camera = Camera(center, azimuth, elevation, scale)
		t = np.linspace(max(0, step - self.trail), step, self._samples) if self.trail else np.array([step])
		points = self._positions(self.paths, t)
		for ball, point in zip(self._balls, points[:, - 1]):
			ball.position = point
		for mask, mesh in self._trails:
			mesh.points = points[mask].reshape(- 1, 3)
		if self._labels:
			for name, label in self._labels.items():
				mean = self.mean_loss(name, step)
				label.SetInput(f"{name} Loss  {mean:.4f}")
			self._step_label.SetInput(f"Step {int(step)}/{self.last_step}")
		camera.apply(self.plotter, self._distance)
		self.plotter.render()
		self._ready = True

	def render(self, step, camera = Camera()):
		"""Return an independent uint8 RGB array of shape (height, width, 3)."""
		self.draw(step, camera)
		return self.plotter.screenshot(transparent_background = False).copy()

	def close(self):
		self.plotter.close()
		self._ready = False

	def __enter__(self):
		return self

	def __exit__(self, *args):
		self.close()
