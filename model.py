from torch import Tensor, nn


class MNISTCNN(nn.Module):
	def __init__(self):
		super().__init__()

		self.features = nn.Sequential(
			nn.Conv2d(1, 8, kernel_size = 3, padding = 1),
			nn.ReLU(),
			nn.MaxPool2d(2),
			nn.Conv2d(8, 16, kernel_size = 3, padding = 1),
			nn.ReLU(),
			nn.MaxPool2d(2),
			nn.Flatten(),
		)

		self.fc1 = nn.Linear(16 * 7 * 7, 32)
		self.relu = nn.ReLU()
		self.fc2 = nn.Linear(32, 10)

	def forward(self, images: Tensor) -> Tensor:
		features = self.features(images)
		hidden = self.relu(self.fc1(features))
		return self.fc2(hidden)
