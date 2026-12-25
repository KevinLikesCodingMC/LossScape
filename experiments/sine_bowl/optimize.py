import torch

from .objective import loss


def main():
	x = torch.tensor(3.0, requires_grad = True)
	y = torch.tensor(4.0, requires_grad = True)
	optimizer = torch.optim.SGD([x, y], lr = 0.05)
	steps = 100

	print("step          x          y       loss")
	for step in range(steps + 1):
		value = loss(x, y)
		if step <= 5 or step % 10 == 0 or step == steps:
			print(f"{step:4d} {x.item():10.5f} {y.item():10.5f} {value.item():10.5f}")
		if step == steps:
			break

		optimizer.zero_grad()
		value.backward()
		optimizer.step()


if __name__ == "__main__":
	main()
