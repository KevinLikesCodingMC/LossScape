import matplotlib.pyplot as plt
import torch

from .objective import loss


def plot_surface():
	axis = torch.linspace(- 5, 5, 121)
	x, y = torch.meshgrid(axis, axis, indexing = "xy")
	z = loss(x, y)

	fig = plt.figure(figsize = (10, 8), layout = "constrained")
	ax = fig.add_subplot(projection = "3d")
	surface = ax.plot_surface(
		x.numpy(), y.numpy(), z.numpy(),
		cmap = "viridis", rstride = 1, cstride = 1,
		linewidth = 0, antialiased = False,
	)
	ax.set(xlabel = "x", ylabel = "y", zlabel = "L(x, y)")
	ax.set_box_aspect((1, 1, 0.65))
	ax.view_init(elev = 36, azim = - 55)
	fig.suptitle("Sine Bowl", fontsize = 20, weight = "bold")
	fig.colorbar(surface, ax = ax, shrink = 0.6, pad = 0.08, label = "Loss")
	return fig


if __name__ == "__main__":
	plot_surface()
	plt.show()
