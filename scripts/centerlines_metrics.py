import numpy as np
from scipy.spatial.distance import directed_hausdorff
import io  # Import explicitly in case open is redefined

def load_centerlines(file_path):
    """
    Load centerline points from MATLAB-generated centerlines.txt and convert to VTK PolyData.
    """

    with io.open(file_path, 'r') as f:
        data = f.read().strip()[1:-1]  # Remove outermost braces
        segments = data.split("},\n{")  # Split into individual segments

        segment_points = np.zeros((0, 3))
        for segment in segments:
            segment = segment.replace("{{", "{").replace("}}", "}")  # Remove extra braces
            segment = segment.strip("{}")  # Strip braces around the segment
            coords = segment.split("},{")  # Split points within the segment

            coords_np = np.zeros((len(coords), 3))
            for i, coord in enumerate(coords):
                try:
                    x, y, z = map(float, coord.strip("{}").split(","))
                    coords_np[i] = [x,y,z]
                except ValueError:
                    print(f"Skipping malformed coordinate: {coord}")
                    continue
            segment_points = np.append(segment_points, coords_np, axis=0)


    return segment_points


def hausdorff_scipy(points1, points2):
    dist = max(directed_hausdorff(points1, points2)[0], directed_hausdorff(points2, points1)[0])
    return dist


def point_cloud_metrics(A, B):
    """
    Compute the mean distance, RMSE, and max distance between two point clouds A and B.

    Parameters:
        A (np.ndarray): Point cloud A of shape (N, 3).
        B (np.ndarray): Point cloud B of shape (M, 3).

    Returns:
        dict: A dictionary containing 'mean_distance', 'rmse', and 'max_distance'.
    """
    if A.shape[1] != 3 or B.shape[1] != 3:
        raise ValueError("Point clouds must have shape Nx3 and Mx3.")

    # Compute pairwise distances
    distances = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)

    # For each point in A, find the closest point in B
    min_distances = np.min(distances, axis=1)

    # Compute metrics
    mean_distance = np.mean(min_distances)
    rmse = np.sqrt(np.mean(min_distances ** 2))
    max_distance = np.max(min_distances)

    return {
        'mean_distance': mean_distance,
        'rmse': rmse,
        'max_distance': max_distance
    }



if __name__ == '__main__':
    centerline1_path = 'C:/Users/Arie/Desktop/centerline_debug/centerline_pts.txt'
    centerline2_path = 'C:/Users/Arie/Desktop/centerline_debug/centerline_pts.txt'
    centerline1 = load_centerlines(centerline1_path)
    centerline2 = load_centerlines(centerline2_path)
    centerline2 = np.random.randn(*centerline2.shape)

    metrics_1_to_2 = point_cloud_metrics(centerline1, centerline2)
    metrics_2_to_1 = point_cloud_metrics(centerline2, centerline1)
    #sanity check scipy's Hausdorff shold be the same as the maximal point_cloud_metrics['max_distance']
    print(hausdorff_scipy(centerline1, centerline2))
    print(metrics_1_to_2, metrics_2_to_1)