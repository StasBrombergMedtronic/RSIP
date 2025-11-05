import nibabel as nib
import numpy as np
import vtkmodules.all as vtk
from vtk.util.numpy_support import numpy_to_vtk
import time

class Visualizer:
    def __init__(self, background_color=(0.1, 0.1, 0.1)):
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(*background_color)

        self.render_window = vtk.vtkRenderWindow()
        self.render_window.AddRenderer(self.renderer)

        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.render_window)

        # Set up standard mouse controls
        self.interactor_style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(self.interactor_style)

        # Picker to detect clicked 3D positions
        self.point_picker = vtk.vtkPointPicker()
        self.point_picker.SetTolerance(0.01)
        self.interactor.SetPicker(self.point_picker)
        # Add observer for shift-click events
        self.interactor.AddObserver("LeftButtonPressEvent", self._on_left_button_press)

        # Manual double-click timing
        self._last_click_time = 0
        self._double_click_threshold = 0.3  # seconds

        # # Picker for points
        # self.point_picker = vtk.vtkPointPicker()
        # self.point_picker.SetTolerance(0.01)  # Adjust tolerance as needed
        #
        # # Text display for picked point coordinates
        # self.point_position_text = vtk.vtkTextActor()
        # self._setup_point_position_display()
        #
        # # Initialize axes but don't show them by default
        # self.axes_widget = None
        # self.add_axes()
        #
        # # Store references to actors for picking
        # self.pickable_actors = []

    def _setup_point_position_display(self):
        """Sets up a text display to show point coordinates."""
        self.point_position_text.SetPosition(10, 30)  # Position in window (pixels)
        self.point_position_text.GetTextProperty().SetFontSize(16)
        self.point_position_text.GetTextProperty().SetColor(1.0, 1.0, 1.0)  # White text
        self.renderer.AddActor2D(self.point_position_text)

        # Add a mouse move observer to update point coordinates
        self.interactor.AddObserver("MouseMoveEvent", self._update_point_position)

    def _update_point_position(self, obj, event):
        """Update the picked point coordinates when the mouse moves."""
        mouse_position = self.interactor.GetEventPosition()

        # Pick the object under the cursor
        self.point_picker.Pick(mouse_position[0], mouse_position[1], 0, self.renderer)
        picked_position = self.point_picker.GetPickPosition()

        # Check if a point was picked
        if self.point_picker.GetPointId() >= 0:
            self.point_position_text.SetInput(
                f"Point: ({picked_position[0]:.2f}, {picked_position[1]:.2f}, {picked_position[2]:.2f})"
            )
        else:
            self.point_position_text.SetInput("Point: None")  # No valid point picked

        self.render_window.Render()

    def _on_left_button_press(self, obj, event):
        """Handle left-click; if Shift is pressed, recenter view on clicked point."""
        current_time = time.time()

        if current_time - self._last_click_time < self._double_click_threshold:
            mouse_x, mouse_y = self.interactor.GetEventPosition()

            # Perform picking
            self.point_picker.Pick(mouse_x, mouse_y, 0, self.renderer)
            picked_pos = self.point_picker.GetPickPosition()

            if picked_pos != (0.0, 0.0, 0.0):  # A valid pick
                camera = self.renderer.GetActiveCamera()
                camera.SetFocalPoint(picked_pos)
                camera.SetViewUp(0, 1, 0)

                # Optionally keep the same distance from camera to new focal point
                cam_pos = np.array(camera.GetPosition())
                focal = np.array(picked_pos)
                direction = cam_pos - np.array(camera.GetFocalPoint())
                camera.SetPosition(focal + direction)

                self.renderer.ResetCameraClippingRange()
                self.render_window.Render()
        # Forward the event to the default interactor style
        self._last_click_time = current_time
        self.interactor_style.OnLeftButtonDown()

    def add_axes(self):
        """Add an interactive axes widget for orientation."""
        axes_actor = vtk.vtkAxesActor()
        self.axes_widget = vtk.vtkOrientationMarkerWidget()
        self.axes_widget.SetOrientationMarker(axes_actor)
        self.axes_widget.SetViewport(0.0, 0.0, 0.2, 0.2)  # Position in the lower-left corner
        self.axes_widget.SetInteractor(self.interactor)
        self.axes_widget.EnabledOn()
        self.axes_widget.InteractiveOn()

    def add_mesh(self, data, affine, color=(1.0, 0.0, 0.0), opacity=1.0, do_smooth=True) -> vtk.vtkPolyData:
        """Convert volumetric data to a mesh and add it to the renderer."""
        vtk_image = self._create_vtk_image(data, affine)
        marching_cubes = vtk.vtkMarchingCubes()
        marching_cubes.SetInputData(vtk_image)
        marching_cubes.SetValue(0, 0.5)  # Use threshold value to extract the isosurface
        marching_cubes.Update()
        mesh = marching_cubes

        if do_smooth:
            taubin_smooth = vtk.vtkWindowedSincPolyDataFilter()
            taubin_smooth.SetInputConnection(mesh.GetOutputPort())
            # Set the number of iterations for the smoothing process
            taubin_smooth.SetNumberOfIterations(20)
            # Passband parameter controls the degree of smoothing (default is 0.1)
            taubin_smooth.SetPassBand(0.1)
            # Ensure that the surface does not shrink
            taubin_smooth.NormalizeCoordinatesOn()
            # Enable boundary smoothing if needed
            taubin_smooth.BoundarySmoothingOff()
            # Enable feature edge smoothing if needed
            taubin_smooth.FeatureEdgeSmoothingOff()
            # Update the filter
            taubin_smooth.Update()
            mesh = taubin_smooth

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(mesh.GetOutputPort())
        mapper.ScalarVisibilityOff()  # Disable scalar visibility to use solid color

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)  # Explicitly set color
        actor.GetProperty().SetOpacity(opacity)  # Set opacity

        self.renderer.AddActor(actor)

        # Add the mesh to the picker
        # self.point_picker.AddPickList(actor)
        # self.point_picker.PickFromListOn()

        return mesh.GetOutput()

    def add_lines(self, points, affine=None, color=(0.0, 0.0, 1.0), line_width=1.0, opacity=1.0):
        """Add lines between points."""
        if affine is None:
            affine = np.eye(4)

        vtk_points = self._convert_points_to_vtk(points, affine)

        # Create lines for the points
        lines = vtk.vtkCellArray()
        for i in range(0, vtk_points.GetNumberOfPoints() - 1):  # Assuming points are paired for lines
            lines.InsertNextCell(2)  # Each line has 2 points
            lines.InsertCellPoint(i)
            lines.InsertCellPoint(i + 1)

        poly_data = vtk.vtkPolyData()
        poly_data.SetPoints(vtk_points)
        poly_data.SetLines(lines)

        # Create the mapper for the lines
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly_data)
        mapper.ScalarVisibilityOff()  # Disable scalar visibility to ensure solid color

        # Create the actor for the lines
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)  # Explicitly set color
        actor.GetProperty().SetLineWidth(line_width)  # Set line width
        actor.GetProperty().SetOpacity(opacity)  # Set opacity

        self.renderer.AddActor(actor)

    def add_points(self, points, affine=None, color=(0.0, 0.0, 1.0), point_size=5.0, opacity=1.0):
        """Add individual points."""
        if affine is None:
            affine = np.eye(4)
        vtk_points = self._convert_points_to_vtk(points, affine)

        # Create vertices for the points
        vertices = vtk.vtkCellArray()
        for i in range(vtk_points.GetNumberOfPoints()):
            vertices.InsertNextCell(1)
            vertices.InsertCellPoint(i)

        poly_data = vtk.vtkPolyData()
        poly_data.SetPoints(vtk_points)
        poly_data.SetVerts(vertices)

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly_data)
        mapper.ScalarVisibilityOff()  # Disable scalar visibility to ensure solid color

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)  # Explicitly set color
        actor.GetProperty().SetPointSize(point_size)  # Set point size
        actor.GetProperty().SetOpacity(opacity)  # Set opacity

        self.renderer.AddActor(actor)

        # Add the actor to the picker
        # self.point_picker.AddPickList(actor)
        # self.pickable_actors.append(actor)
        # self.point_picker.PickFromListOn()

    def show(self):
        """Start the visualization."""
        self.render_window.Render()
        self.interactor.Start()

    def _create_vtk_image(self, data, affine):
        """Convert numpy data to a VTK image positioned in world coordinates."""
        vtk_data = numpy_to_vtk(data.ravel(order='F'), deep=True, array_type=vtk.VTK_FLOAT)

        image_data = vtk.vtkImageData()
        image_data.SetDimensions(data.shape)
        image_data.GetPointData().SetScalars(vtk_data)

        origin = affine[:3, 3]
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        direction = np.array(affine[:3, :3]) / spacing

        image_data.SetOrigin(origin)
        image_data.SetSpacing(spacing)
        image_data.SetDirectionMatrix(direction.flatten())

        return image_data

    def _convert_points_to_vtk(self, points, affine):
        """Convert numpy points to VTK points using the affine matrix."""
        vtk_points = vtk.vtkPoints()
        for point in points:
            voxel_coord = np.append(point, 1)  # Convert to homogeneous coordinates
            world_coord = np.dot(affine, voxel_coord)[:3]
            vtk_points.InsertNextPoint(world_coord)
        return vtk_points

    def _convert_points_to_vtk_lines(self, points, affine):
        """Convert numpy points to VTK points and lines."""
        vtk_points = vtk.vtkPoints()
        vtk_lines = vtk.vtkCellArray()

        for i, point in enumerate(points):
            voxel_coord = np.append(point, 1)  # Convert to homogeneous coordinates
            world_coord = np.dot(affine, voxel_coord)[:3]
            vtk_points.InsertNextPoint(world_coord)
            if i > 0:
                line = vtk.vtkLine()
                line.GetPointIds().SetId(0, i - 1)
                line.GetPointIds().SetId(1, i)
                vtk_lines.InsertNextCell(line)

        return vtk_points, vtk_lines
