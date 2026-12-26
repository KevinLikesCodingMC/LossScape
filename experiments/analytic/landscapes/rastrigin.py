import torch


EXTENT = 2.6
START = (1.53, - 1.48)
LR = 0.001
STEPS = 500
# Compensate for the loss scale in methods that use unnormalized gradients.
LR_OVERRIDES = {"SGD": 0.05, "Momentum": 0.05, "Nesterov": 0.05}


def loss(x, y):
	return 0.02 * (
		x ** 2 + y ** 2
		+ 10 * (2 - torch.cos(2 * torch.pi * x) - torch.cos(2 * torch.pi * y))
	)
