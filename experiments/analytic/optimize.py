from argparse import ArgumentParser

import torch

from . import landscapes


OPTIMIZERS = {
	"SGD": (torch.optim.SGD, {}),
	"Momentum": (torch.optim.SGD, dict(momentum = 0.95)),
	"Nesterov": (torch.optim.SGD, dict(momentum = 0.95, nesterov = True)),
	"Adam": (torch.optim.Adam, {}),
	"Adagrad": (torch.optim.Adagrad, {}),
	"RMSprop": (torch.optim.RMSprop, {}),
}


def optimize_batch(landscape, starts, name = "SGD"):
	"""Return independent trajectories of shape (balls, steps + 1, 3)."""
	steps = landscape.STEPS
	lr = getattr(landscape, "LR_OVERRIDES", {}).get(name, landscape.LR)
	method, options = OPTIMIZERS[name]
	points = torch.tensor(starts, dtype = torch.float32, requires_grad = True)
	optimizer = method([points], lr = lr, **options)
	paths = points.new_empty((len(points), steps + 1, 3))

	for step in range(steps + 1):
		values = landscape.loss(points[:, 0], points[:, 1])
		paths[:, step, :2] = points.detach()
		paths[:, step, 2] = values.detach()
		if step == steps:
			break

		optimizer.zero_grad()
		# Summing independent losses preserves each point's gradient at any batch size.
		values.sum().backward()
		optimizer.step()

	return paths.numpy()


if __name__ == "__main__":
	parser = ArgumentParser()
	landscapes.add_landscape_argument(parser)
	landscape = landscapes.load(parser.parse_args().landscape)
	path = optimize_batch(landscape, [landscape.START])[0]
	print("step          x          y       loss")
	for step, (x, y, value) in enumerate(path):
		if step <= 5 or step % 10 == 0:
			print(f"{step:4d} {x:10.5f} {y:10.5f} {value:10.5f}")
