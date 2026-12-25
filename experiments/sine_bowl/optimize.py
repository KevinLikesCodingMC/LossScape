import torch

from .objective import loss


def optimize(steps = 100, lr = 0.05, start = (3.0, 4.0)):
	x, y = (torch.tensor(float(v), requires_grad = True) for v in start)
	optimizer = torch.optim.SGD([x, y], lr = lr)
	trajectory = []

	for step in range(steps + 1):
		value = loss(x, y)
		trajectory.append((x.item(), y.item(), value.item()))
		if step == steps:
			break

		optimizer.zero_grad()
		value.backward()
		optimizer.step()

	return trajectory


if __name__ == "__main__":
	print("step          x          y       loss")
	for step, (x, y, value) in enumerate(optimize()):
		if step <= 5 or step % 10 == 0:
			print(f"{step:4d} {x:10.5f} {y:10.5f} {value:10.5f}")
