"""LossScape Player."""

import numpy as np


def load(filename):
	fields = ("x", "y", "z", "trajectory")
	with np.load(filename, allow_pickle = False) as data:
		for key in fields:
			if key not in data:
				raise ValueError(f"Missing array: {key}")
		x, y, z, path = (data[key] for key in fields)

	for key, array in zip(fields, (x, y, z, path)):
		if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
			raise ValueError(f"{key} must contain finite real numbers")
	if x.ndim != 2 or min(x.shape) < 2 or x.shape != y.shape or x.shape != z.shape:
		raise ValueError("x, y and z must share a grid shape (M, N), with M, N >= 2")
	if path.ndim == 2:
		path = path[None, ...]
	if path.ndim != 3 or path.shape[2] != 3 or min(path.shape) < 1:
		raise ValueError("trajectory must have shape (B, T, 3), with B, T >= 1")
	return x, y, z, path
