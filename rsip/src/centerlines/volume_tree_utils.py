import vtk
from vtk.util import numpy_support as nps

import numpy as np
from evo.skeleton_graph.volume_tree import VolumeTree

from pathlib import Path
from rsip.src.centerlines.utils import int_to_rgb

def volume_tree_to_vtk_mesh(
    volume_tree,
    radii_in_voxels: bool = False,
    tube_sides: int = 16,
    tube_capping: bool = True,
    scale_radius: float = 1.0,
    affine: np.ndarray | None = None,
    color: tuple[int, int, int] | None = None
) -> "vtk.vtkPolyData":
    """
    Convert a VolumeTree into a single tubular vtkPolyData mesh.

    Parameters
    ----------
    volume_tree : VolumeTree
        The input volume tree instance.
    radii_in_voxels : bool
        If True, node.radius is in voxels and converted to mm using volume_tree.voxel_size.
    tube_sides : int
        Number of sides for the tube.
    tube_capping : bool
        Whether to cap tube ends.
    scale_radius : float
        Global radius scaling factor.
    affine : np.ndarray, optional
        4x4 affine transformation matrix.
        Affects both node coordinates and radius (scaling).
    color : tuple[int,int,int], optional
        Fixed RGB color (0-255) to assign to the mesh.

    Returns
    -------
    vtk.vtkPolyData
        Combined tubular mesh of the VolumeTree.
    """

    append = vtk.vtkAppendPolyData()  # modern VTK has no SetMergePoints

    # Identity affine if none provided
    if affine is None:
        affine = np.eye(4)

    # Compute mean spatial scaling from affine
    spatial_scale = float(np.mean(np.linalg.norm(affine[:3, :3], axis=0)))

    def node_radius_mm(node):
        """Compute radius in mm, scaled by affine and optional user factor."""
        r=float(node.radius)
        if r<=0:
            r=0
        if radii_in_voxels:
            vs = np.array(volume_tree.voxel_size, dtype=float)
            mm_per_vox = float(np.mean(vs))
            r *= mm_per_vox
            return r * scale_radius * spatial_scale
        else:
            return r


    for branch in volume_tree.branches:
        nodes = branch.nodes
        if len(nodes) < 2:
            continue

        pts = vtk.vtkPoints()
        lines = vtk.vtkCellArray()
        radii_array = vtk.vtkDoubleArray()
        radii_array.SetName("Radius")

        id_list = vtk.vtkIdList()

        for n in nodes:
            zyx = np.array(n.zyx_vox, dtype=float)
            z, y, x = zyx
            # Apply affine to coordinates
            zyx = np.array([z, y, x, 1.0])
            zw, yw, xw = (affine @ zyx)[:3]

            pid = pts.InsertNextPoint(zw, yw, xw)
            id_list.InsertNextId(pid)
            radii_array.InsertNextValue(node_radius_mm(n))

        # Build polyline for this branch
        lines.InsertNextCell(id_list)

        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetLines(lines)
        poly.GetPointData().SetScalars(radii_array)

        tube = vtk.vtkTubeFilter()
        tube.SetInputData(poly)
        tube.SetNumberOfSides(int(tube_sides))
        tube.SetCapping(1 if tube_capping else 0)
        tube.SetRadius(1.0)
        tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
        tube.Update()

        append.AddInputData(tube.GetOutput())

    # Combine all tubes
    append.Update()

    # Clean merged data (remove duplicates)
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(append.GetOutputPort())
    cleaner.Update()

    # Compute normals for smooth shading
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(cleaner.GetOutputPort())
    normals.AutoOrientNormalsOn()
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.Update()

    mesh = vtk.vtkPolyData()
    mesh.ShallowCopy(normals.GetOutput())

    # --- Add fixed color if requested ---
    if color is not None:
        num_points = mesh.GetNumberOfPoints()
        colors = vtk.vtkUnsignedCharArray()
        colors.SetNumberOfComponents(3)
        colors.SetName("Colors")
        for _ in range(num_points):
            colors.InsertNextTuple3(*color)
        mesh.GetPointData().SetScalars(colors)

    return mesh


def write_volume_tree_list(volume_trees:list[VolumeTree], affine, root_folder: str | Path):
    append = vtk.vtkAppendPolyData()

    for i, volume_tree in enumerate(volume_trees):
        if i>0:
            volume_tree.write(root_folder / f'skeleton_graph_128_{i}.graph')
        else:
            volume_tree.write(root_folder / 'skeleton_graph_128.graph')



        mesh = volume_tree_to_vtk_mesh(volume_tree,
                                       radii_in_voxels=False,  # set True if node.radius is in voxels
                                       tube_sides=24,
                                       tube_capping=True,
                                       scale_radius=1.0,
                                       affine=affine,
                                       color = int_to_rgb(i))
        append.AddInputData(mesh)

    append.Update()
    all_tubes_mesh = vtk.vtkPolyData()
    all_tubes_mesh.ShallowCopy(append.GetOutput())
    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(all_tubes_mesh)
    writer.SetFileName(root_folder/f'skeleton_graph_128.vtk')
    writer.SetFileTypeToBinary()
    writer.Write()