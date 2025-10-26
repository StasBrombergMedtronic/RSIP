import numpy as np


def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    eps = np.finfo(vector.dtype).eps if np.issubdtype(vector.dtype, np.floating) else np.finfo(vector.astype(float).dtype).eps
    norm = norm if norm > eps else eps
    return vector / norm
    