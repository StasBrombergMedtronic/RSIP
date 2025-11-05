import vtk

def load_centerlines(file_path):
    """
    Load centerline points from MATLAB-generated centerlines.txt and convert to VTK PolyData.
    """
    points = vtk.vtkPoints()
    lines = vtk.vtkCellArray()

    with open(file_path, 'r') as f:
        data = f.read().strip()[1:-1]  # Remove outermost braces
        segments = data.split("},\n{")  # Split into individual segments

        for segment in segments:
            segment = segment.replace("{{", "{").replace("}}", "}")  # Remove extra braces
            segment = segment.strip("{}")  # Strip braces around the segment
            coords = segment.split("},{")  # Split points within the segment

            segment_points = []
            for coord in coords:
                try:
                    x, y, z = map(float, coord.strip("{}").split(","))
                    point_id = points.InsertNextPoint(x, y, z)
                    segment_points.append(point_id)
                except ValueError:
                    print(f"Skipping malformed coordinate: {coord}")
                    continue

            if len(segment_points) > 1:
                line = vtk.vtkPolyLine()
                line.GetPointIds().SetNumberOfIds(len(segment_points))
                for i, point_id in enumerate(segment_points):
                    line.GetPointIds().SetId(i, point_id)
                lines.InsertNextCell(line)

    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetLines(lines)

    print("Number of points:", polydata.GetNumberOfPoints())
    print("Number of lines:", polydata.GetNumberOfCells())

    return polydata

def load_stl(file_path):
    """
    Load an STL file and return the VTK PolyData object.
    """
    reader = vtk.vtkSTLReader()
    reader.SetFileName(file_path)
    reader.Update()
    return reader.GetOutput()

def visualize_vessel_and_centerlines(vessel_polydata, centerline_polydata):
    """
    Visualize the vessel (STL) and centerlines together in the same VTK scene.
    """
    # Create vessel actor
    vessel_mapper = vtk.vtkPolyDataMapper()
    vessel_mapper.SetInputData(vessel_polydata)

    vessel_actor = vtk.vtkActor()
    vessel_actor.SetMapper(vessel_mapper)
    vessel_actor.GetProperty().SetOpacity(0.3)  # Translucent vessel
    vessel_actor.GetProperty().SetColor(0.0, 0.5, 1.0)  # Light blue

    # Create centerline actor
    centerline_mapper = vtk.vtkPolyDataMapper()
    centerline_mapper.SetInputData(centerline_polydata)

    centerline_actor = vtk.vtkActor()
    centerline_actor.SetMapper(centerline_mapper)
    centerline_actor.GetProperty().SetColor(1.0, 0.0, 0.0)  # Red
    centerline_actor.GetProperty().SetLineWidth(3.0)

    # Create the renderer and add actors
    renderer = vtk.vtkRenderer()
    renderer.AddActor(vessel_actor)
    renderer.AddActor(centerline_actor)
    renderer.SetBackground(0.1, 0.1, 0.1)  # Dark gray background

    # Create render window and interactor
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)

    interactor_style = vtk.vtkInteractorStyleTrackballCamera()
    interactor.SetInteractorStyle(interactor_style)

    # Adjust the camera and render
    renderer.ResetCamera()
    render_window.Render()
    interactor.Start()

# File paths
centerline_file_path = r"C:/Users/Arie/Desktop/smooth_centerlines.txt"
stl_file_path = r"C:/Users/Arie/Desktop/vessels.stl"

# Load data
print("Loading centerlines...")
centerlines_polydata = load_centerlines(centerline_file_path)
print("Loading vessel STL...")
vessel_polydata = load_stl(stl_file_path)

# Visualize
print("Visualizing vessel and centerlines...")
visualize_vessel_and_centerlines(vessel_polydata, centerlines_polydata)
print("Visualization complete!")
