from argparse import ArgumentParser
from subprocess import CalledProcessError

from . import camera_curve, DEFAULT_CAMERA, render


def main():
	parser = ArgumentParser(description = "Preview or export SGD vs Adam")
	parser.add_argument("file", nargs = "?")
	parser.add_argument("--speed", type = float, default = 20, help = "Steps per second")
	parser.add_argument("--start", type = int, default = 0)
	parser.add_argument("--end", type = int)
	parser.add_argument("--fps", type = int, default = 30)
	parser.add_argument("--size", nargs = 2, type = int, metavar = ("WIDTH", "HEIGHT"))
	parser.add_argument("--camera", action = "append", nargs = 7, type = float,
		metavar = ("T", "AZ", "EL", "SCALE", "X", "Y", "Z"))
	parser.add_argument("-o", "--output", help = "New MP4 file (omit for interactive preview)")
	args = parser.parse_args()
	try:
		args.camera = camera_curve(*args.camera) if args.camera else DEFAULT_CAMERA
		render(**vars(args))
	except (ValueError, OSError, CalledProcessError) as error:
		parser.error(str(error))


if __name__ == "__main__":
	main()
