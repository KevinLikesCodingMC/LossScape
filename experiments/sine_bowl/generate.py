from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .objective import surface
from .optimize import OPTIMIZERS, START, optimize_batch


def generate(count, compare = False):
	if count < 1:
		raise ValueError("Expected at least one starting point")

	starts = np.random.default_rng(42).uniform(- 4.5, 4.5, (count, 2))
	starts[0] = START
	methods = list(OPTIMIZERS) if compare else ["SGD"]
	trajectory = np.concatenate([optimize_batch(starts, name) for name in methods])

	extent = max(5, int(np.ceil(np.abs(trajectory[:, :, :2]).max() + 0.25)))
	x, y, z = surface(extent)
	scene = dict(x = x, y = y, z = z, trajectory = trajectory)
	if compare:
		scene["names"] = np.repeat(methods, count)
	return scene


def main():
	parser = ArgumentParser()
	parser.add_argument("--balls", type = int, help = "Starting points per optimizer (default 12, or 1 with --compare)")
	parser.add_argument("--compare", action = "store_true", help = "Run all optimizers from the same starting points")
	args = parser.parse_args()
	count = args.balls
	if count is None:
		count = 1 if args.compare else 12
	try:
		scene = generate(count, args.compare)
	except ValueError as error:
		parser.error(str(error))

	filename = "sine_bowl_compare.npz" if args.compare else "sine_bowl.npz"
	output = Path(__file__).resolve().parents[2] / "data" / filename
	output.parent.mkdir(exist_ok = True)
	np.savez(output, **scene)
	print(output)


if __name__ == "__main__":
	main()
