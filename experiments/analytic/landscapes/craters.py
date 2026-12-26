import numpy as np
import torch


START = (6.0, 0.0)
STEPS = 240
COMPARE_METHODS = ("SGD", "Adam")
LR = 1
LR_OVERRIDES = {"Adam": 0.5}


def _craters():
	# Stagger the rows and keep the terrain independent of the starting points.
	rng = np.random.default_rng(17)
	rows = []
	for i in range(6):
		for j in range(5 - i % 2):
			x = 4.5 - 1.63 * i + rng.uniform(- 0.45, 0.45)
			y = 1.9 * (j - 2 + 0.5 * (i % 2)) + rng.uniform(- 0.42, 0.42)
			radius = rng.uniform(0.38, 0.76)
			depth = radius * rng.uniform(0.85, 2.45)
			rows.append((x, y, radius, depth))
	return torch.tensor(rows, dtype = torch.float64)


CRATERS = _craters()


def sample(rng, count):
	y = np.roll(np.linspace(- 4, 4, count), - (count // 2))
	y[0] = START[1]
	return np.column_stack((rng.uniform(5.8, 6.2, count), y))


def grid(trajectory):
	length, width = 7, 5
	if trajectory is not None:
		length = max(length, float(np.abs(trajectory[:, :, 0]).max()) + 0.3)
		width = max(width, float(np.abs(trajectory[:, :, 1]).max()) + 0.3)
	return torch.meshgrid(torch.linspace(- length, length, 281), torch.linspace(- width, width, 201), indexing = "xy")


def loss(x, y):
	cx, cy, radius, depth = CRATERS.to(x).unbind(1)
	r2 = (x[..., None] - cx) ** 2 + (y[..., None] - cy) ** 2
	pits = depth * torch.exp(- 0.5 * r2 / radius ** 2)
	slope = 0.64 * torch.sqrt((x + 6) ** 2 + 0.36) + 0.018 * y ** 2
	return slope - pits.sum(dim = - 1)
