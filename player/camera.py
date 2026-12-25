import numpy as np
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkRenderingCore import vtkCellPicker


def setup_camera(plotter, surface):
	camera = plotter.camera
	style = plotter.iren.style
	mouse = plotter.iren.interactor
	picker = vtkCellPicker()
	picker.PickFromListOn()
	picker.AddPickList(surface)
	picker.SetTolerance(0.0005)
	pivot = np.array(surface.center)
	rotating = False

	def pick():
		if picker.Pick(*mouse.GetEventPosition(), 0, plotter.renderer):
			return np.array(picker.GetPickPosition())
		return np.array(camera.focal_point)

	def refresh():
		plotter.reset_camera_clipping_range()
		plotter.render()

	def home():
		pivot[:] = surface.center
		camera.parallel_projection = True
		plotter.view_vector((- 6, 4, 6), viewup = (0, 0, 1))
		plotter.reset_camera(bounds = surface.bounds)
		refresh()

	def focus():
		point = pick()
		pivot[:] = point
		camera.position = point + (np.array(camera.position) - camera.focal_point)
		camera.focal_point = point
		refresh()

	def projection():
		if camera.parallel_projection:
			plotter.disable_parallel_projection()
		else:
			plotter.enable_parallel_projection()
		refresh()

	def button(_, event):
		nonlocal rotating
		rotating = event == "LeftButtonPressEvent"

	def move(*args):
		if not rotating:
			return style.OnMouseMove()

		dx, dy = np.subtract(mouse.GetEventPosition(), mouse.GetLastEventPosition())
		scale = 90 / plotter.window_size[1]
		elevation = - np.degrees(np.arcsin(camera.direction[2]))
		angle = np.clip(elevation - dy * scale, - 89, 89) - elevation
		# Panning changes the framing, not the orbit pivot.
		rotation = vtkTransform()
		rotation.RotateZ(- dx * scale)
		rotation.RotateWXYZ(- angle, np.cross(camera.direction, (0, 0, 1)))
		eye = rotation.TransformPoint(camera.position - pivot)
		target = rotation.TransformPoint(camera.focal_point - pivot)
		camera.position = pivot + eye
		camera.focal_point = pivot + target
		camera.up = (0, 0, 1)
		refresh()

	def zoom(_, event):
		point = pick()
		factor = 1 / 1.15 if event == "MouseWheelForwardEvent" else 1.15
		if camera.parallel_projection:
			camera.parallel_scale *= factor
			offset = (point - camera.focal_point) * (1 - factor)
			camera.position = camera.position + offset
			camera.focal_point = camera.focal_point + offset
		else:
			camera.position = point + (camera.position - point) * factor
			camera.focal_point = point + (camera.focal_point - point) * factor
		refresh()

	for event in ("LeftButtonPressEvent", "LeftButtonReleaseEvent"):
		style.RemoveObservers(event)
		style.AddObserver(event, button)
	style.AddObserver("MouseMoveEvent", move)
	style.AddObserver("MouseWheelForwardEvent", zoom)
	style.AddObserver("MouseWheelBackwardEvent", zoom)

	def character(_, event):
		if mouse.GetKeySym().lower() not in ("f", "p", "r"):
			style.OnChar()

	style.AddObserver("CharEvent", character)
	for key, callback in (("f", focus), ("p", projection), ("Home", home)):
		plotter.add_key_event(key, callback)
	home()
