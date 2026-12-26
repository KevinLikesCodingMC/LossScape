from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import landscapes
from .optimize import OPTIMIZERS, optimize_batch


def generate(landscape, count, compare = False):
	if count < 1:
		raise ValueError("Expected at least one starting point")

	rng = np.random.default_rng(42)
	if hasattr(landscape, "sample"):
		starts = landscape.sample(rng, count)
	else:
		limit = 0.9 * landscape.EXTENT
		starts = rng.uniform(- limit, limit, (count, 2))
	starts[0] = landscape.START
	methods = list(getattr(landscape, "COMPARE_METHODS", OPTIMIZERS)) if compare else ["SGD"]
	trajectory = np.concatenate([optimize_batch(landscape, starts, name) for name in methods])
	if not np.isfinite(trajectory).all():
		raise ValueError("Non-finite trajectory, check the learning rate and starting points")

	x, y, z = landscapes.surface(landscape, trajectory)
	scene = dict(x = x, y = y, z = z, trajectory = trajectory)
	if compare:
		scene["names"] = np.repeat(methods, count)
	return scene


def main():
	parser = ArgumentParser()
	landscapes.add_landscape_argument(parser)
	parser.add_argument("--balls", type = int, help = "Starting points per optimizer (default 12, or 1 with --compare)")
	parser.add_argument("--compare", action = "store_true", help = "Run the landscape's selected optimizers from the same starting points")
	args = parser.parse_args()
	count = args.balls
	if count is None:
		count = 1 if args.compare else 12
	try:
		scene = generate(landscapes.load(args.landscape), count, args.compare)
	except ValueError as error:
		parser.error(str(error))

	suffix = "_compare" if args.compare else ""
	filename = f"{args.landscape}{suffix}.npz"
	output = Path(__file__).resolve().parents[2] / "data" / filename
	output.parent.mkdir(exist_ok = True)
	np.savez(output, **scene)
	print(output)


if __name__ == "__main__":
	main()
