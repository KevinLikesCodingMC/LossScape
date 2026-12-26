import numpy as np
import torch


VALLEY_COEFFICIENT = 5
LOSS_SCALE = 0.125
START = (- 0.4, 0.22)
LR = 0.001 / LOSS_SCALE
STEPS = 2000
LR_OVERRIDES = {
	"SGD": LR,
	"Momentum": LR,
	"Nesterov": LR,
	"Adam": 0.01,
	"Adagrad": 0.035,
	"RMSprop": 0.0035,
}


def loss(x, y):
	return LOSS_SCALE * ((1 - x) ** 2 + VALLEY_COEFFICIENT * (y - x ** 2) ** 2)


def sample(rng, count):
	x = rng.uniform(- 0.4, 1.2, count)
	return np.column_stack((x, x ** 2 + rng.uniform(- 0.055, 0.055, count)))


def grid(trajectory):
	# Use the unscaled level to keep the sampling domain independent of LOSS_SCALE.
	level = 2.5
	right = 1.45
	near_width = 0.15
	if trajectory is not None:
		x, y, z = trajectory.T
		level = max(level, float(z.max()) / LOSS_SCALE + 0.1)
		near_width = max(near_width, float((y - x ** 2).max()) + 0.01)
		right = max(right, float(x.max()) + 0.05)
	axis = torch.linspace(1 - np.sqrt(level), right, 261)
	x, t = torch.meshgrid(axis, torch.linspace(- 1, 1, 101), indexing = "xy")
	width = torch.sqrt((level - (1 - x) ** 2).clamp_min(0) / VALLEY_COEFFICIENT)
	# Keep the near rim low while sampling the valley floor at t = 0.
	return x, x ** 2 + t * torch.where(t > 0, width.clamp_max(near_width), width)
