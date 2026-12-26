from argparse import ArgumentParser

import matplotlib.pyplot as plt

from . import landscapes


def plot_surface(landscape):
	fig = plt.figure(figsize = (10, 8), layout = "constrained")
	ax = fig.add_subplot(projection = "3d")
	mesh = ax.plot_surface(
		*landscapes.surface(landscape),
		cmap = "viridis", rstride = 1, cstride = 1,
		linewidth = 0, antialiased = False,
	)
	ax.set(xlabel = "x", ylabel = "y", zlabel = "L(x, y)")
	ax.set_box_aspect((1, 1, 0.65))
	ax.view_init(elev = 36, azim = - 55)
	fig.suptitle(landscape.__name__.split(".")[- 1].replace("_", " ").title(), fontsize = 20, weight = "bold")
	fig.colorbar(mesh, ax = ax, shrink = 0.6, pad = 0.08, label = "Loss")
	return fig


if __name__ == "__main__":
	parser = ArgumentParser()
	landscapes.add_landscape_argument(parser)
	plot_surface(landscapes.load(parser.parse_args().landscape))
	plt.show()
