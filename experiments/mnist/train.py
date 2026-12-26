from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from models.mnist_cnn import MNISTCNN


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"


def train(model, loader, criterion, optimizer, device):
	model.train()
	total_loss = 0
	correct = 0

	for images, labels in loader:
		images = images.to(device)
		labels = labels.to(device)

		optimizer.zero_grad()
		logits = model(images)
		loss = criterion(logits, labels)
		loss.backward()
		optimizer.step()

		total_loss += loss.detach() * labels.size(0)
		correct += (logits.argmax(dim = 1) == labels).sum()

	count = len(loader.dataset)
	return total_loss.item() / count, correct.item() / count


@torch.no_grad()
def evaluate(model, loader, criterion, device):
	model.eval()
	total_loss = 0
	correct = 0

	for images, labels in loader:
		images = images.to(device)
		labels = labels.to(device)

		logits = model(images)
		loss = criterion(logits, labels)

		total_loss += loss * labels.size(0)
		correct += (logits.argmax(dim = 1) == labels).sum()

	count = len(loader.dataset)
	return total_loss.item() / count, correct.item() / count


def main():
	torch.manual_seed(42)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	batch_size = 256
	epochs = 10

	train_data = MNIST(DATA_DIR, train = True, transform = ToTensor(), download = True)
	test_data = MNIST(DATA_DIR, train = False, transform = ToTensor(), download = True)
	train_loader = DataLoader(train_data, batch_size = batch_size, shuffle = True)
	test_loader = DataLoader(test_data, batch_size = batch_size)

	model = MNISTCNN().to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

	start = perf_counter()
	for epoch in range(1, epochs + 1):
		train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
		test_loss, test_acc = evaluate(model, test_loader, criterion, device)
		print(
			f"Epoch {epoch}/{epochs} | Train loss {train_loss:.5f} acc {train_acc:.2%} "
			f"| Test loss {test_loss:.5f} acc {test_acc:.2%}",
			flush = True,
		)

	print(f"Training and evaluation: {perf_counter() - start:.2f}s")
	checkpoint = CHECKPOINT_DIR / "mnist.pth"
	checkpoint.parent.mkdir(exist_ok = True)
	torch.save(model.state_dict(), checkpoint)


if __name__ == "__main__":
	main()
