import torch
from torch import Tensor


EXTENT = 5
START = (3.0, 4.0)
LR = 0.04
STEPS = 100


def loss(x: Tensor, y: Tensor) -> Tensor:
	return (
		0.03 * (x ** 2 + y ** 2)
		+ 0.5 * torch.sin(2 * x)
		+ 0.3 * torch.sin(3 * y)
		+ 0.4 * torch.sin(x + y)
		+ 1.2
	)
