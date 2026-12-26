import torch

from .objective import loss


START = (3.0, 4.0)
OPTIMIZERS = {
	"SGD": (torch.optim.SGD, {}),
	"Momentum": (torch.optim.SGD, dict(momentum = 0.95)),
	"Nesterov": (torch.optim.SGD, dict(momentum = 0.95, nesterov = True)),
	"Adam": (torch.optim.Adam, {}),
	"Adagrad": (torch.optim.Adagrad, {}),
	"RMSprop": (torch.optim.RMSprop, {}),
}


def optimize_batch(starts, name = "SGD", *, steps = 100, lr = 0.04):
	"""Return independent trajectories of shape (balls, steps + 1, 3)."""
	method, options = OPTIMIZERS[name]
	points = torch.tensor(starts, dtype = torch.float32, requires_grad = True)
	optimizer = method([points], lr = lr, **options)
	paths = points.new_empty((len(points), steps + 1, 3))

	for step in range(steps + 1):
		values = loss(points[:, 0], points[:, 1])
		paths[:, step, :2] = points.detach()
		paths[:, step, 2] = values.detach()
		if step == steps:
			break

		optimizer.zero_grad()
		# Summing independent losses preserves each point's gradient at any batch size.
		values.sum().backward()
		optimizer.step()

	return paths.numpy()


def optimize(steps = 100, lr = 0.05, start = START):
	path = optimize_batch([start], steps = steps, lr = lr)[0]
	return list(map(tuple, path.tolist()))


if __name__ == "__main__":
	print("step          x          y       loss")
	for step, (x, y, value) in enumerate(optimize()):
		if step <= 5 or step % 10 == 0:
			print(f"{step:4d} {x:10.5f} {y:10.5f} {value:10.5f}")
