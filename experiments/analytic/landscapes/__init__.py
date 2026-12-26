from importlib import import_module
from pkgutil import iter_modules

import numpy as np
import torch


def add_landscape_argument(parser):
	names = sorted(m.name for m in iter_modules(__path__) if not m.name.startswith("_"))
	parser.add_argument("landscape", choices = names)


def load(name):
	return import_module(f".{name}", __name__)


def surface(landscape, trajectory = None):
	if hasattr(landscape, "grid"):
		x, y = landscape.grid(trajectory)
	else:
		extent = landscape.EXTENT
		if trajectory is not None:
			extent = max(extent, int(np.ceil(np.abs(trajectory[:, :, :2]).max() + 0.25)))
		axis = torch.linspace(- extent, extent, max(121, int(24 * extent) + 1))
		x, y = torch.meshgrid(axis, axis, indexing = "xy")
	return x.numpy(), y.numpy(), landscape.loss(x, y).numpy()
