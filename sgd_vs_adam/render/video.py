from math import ceil, isfinite
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile


def export_video(scene, output, *, duration, fps = 30):
	"""Stream scene(t) RGB frames to MP4. Both endpoints are sampled."""
	if not isfinite(duration) or duration <= 0 or not isfinite(fps) or fps <= 0:
		raise ValueError("Duration and fps must be positive and finite")
	output = Path(output)
	if output.suffix.lower() != ".mp4":
		raise ValueError("Expected an MP4 output path")
	if output.exists():
		raise FileExistsError(f"Output already exists: {output}")
	output.parent.mkdir(parents = True, exist_ok = True)
	count = max(2, ceil(duration * fps))
	first = scene(0.0)
	if first.ndim != 3 or first.shape[2] != 3 or first.dtype != "uint8":
		raise ValueError("Expected uint8 RGB frames")
	height, width, _ = first.shape
	if min(width, height) <= 0 or width % 2 or height % 2:
		raise ValueError("MP4 requires positive even dimensions")

	temp = Path(__file__).resolve().parents[2] / "temp"
	temp.mkdir(exist_ok = True)
	with NamedTemporaryFile(dir = temp, suffix = ".mp4", delete = False) as file:
		staging = Path(file.name)
	try:
		command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
			"-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
			"-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(staging)]
		with subprocess.Popen(command, stdin = subprocess.PIPE) as process:
			for index in range(count):
				image = first if index == 0 else scene(index / (count - 1))
				if image.shape != first.shape or image.dtype != first.dtype:
					raise ValueError(f"Frame {index} must be uint8 RGB with shape {first.shape}")
				process.stdin.write(image.tobytes())
		if process.returncode:
			raise subprocess.CalledProcessError(process.returncode, command)
		with staging.open("rb") as source, output.open("xb") as target:
			try:
				shutil.copyfileobj(source, target)
			except BaseException:
				target.close()
				output.unlink(missing_ok = True)
				raise
	finally:
		staging.unlink(missing_ok = True)
	return output
