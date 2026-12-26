EXTENT = 5
START = (- 0.3, 0.2)
LR = 0.05
STEPS = 500
LR_OVERRIDES = {
	"Momentum": 0.03,
	"Nesterov": 0.03,
	"Adam": 0.02,
	"Adagrad": 0.3,
	"RMSprop": 0.01,
}


def loss(x, y):
	return 0.01 * (
		(x ** 2 + y - 11) ** 2
		+ (x + y ** 2 - 7) ** 2
	)
