from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from .objective import loss
from .optimize import optimize


DATA = Path(__file__).resolve().parents[2] / "data" / "sine_bowl.npz"


if __name__ == "__main__":
	parser = ArgumentParser()
	parser.add_argument("--balls", type = int, default = 12)
	count = parser.parse_args().balls
	if count < 1:
		parser.error("--balls must be positive")

	starts = np.random.default_rng(42).uniform(- 4.5, 4.5, (count, 2))
	starts[0] = (3, 4)
	trajectory = np.array([optimize(lr = 0.04, start = point) for point in starts])

	extent = max(5, int(np.ceil(np.abs(trajectory[:, :, :2]).max() + 0.25)))
	axis = torch.linspace(- extent, extent, 24 * extent + 1)
	x, y = torch.meshgrid(axis, axis, indexing = "xy")
	z = loss(x, y)

	DATA.parent.mkdir(exist_ok = True)
	np.savez(DATA, x = x.numpy(), y = y.numpy(), z = z.numpy(), trajectory = trajectory)
	print(DATA)
