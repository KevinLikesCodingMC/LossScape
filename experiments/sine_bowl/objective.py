import torch
from torch import Tensor


def loss(x: Tensor, y: Tensor) -> Tensor:
	return (
		0.1 * (x ** 2 + y ** 2)
		+ torch.sin(2 * x)
		+ torch.sin(3 * y)
		+ torch.sin(x + y)
		+ 3
	)
