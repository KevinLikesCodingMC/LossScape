import torch
from torch import Tensor


def loss(x: Tensor, y: Tensor) -> Tensor:
	return (
		0.03 * (x ** 2 + y ** 2)
		+ 0.5 * torch.sin(2 * x)
		+ 0.3 * torch.sin(3 * y)
		+ 0.4 * torch.sin(x + y)
		+ 1.2
	)


def surface(extent = 5):
	axis = torch.linspace(- extent, extent, 24 * extent + 1)
	x, y = torch.meshgrid(axis, axis, indexing = "xy")
	return x.numpy(), y.numpy(), loss(x, y).numpy()
