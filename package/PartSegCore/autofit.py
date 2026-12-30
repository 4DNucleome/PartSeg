from collections.abc import Sequence
from math import acos, pi, sqrt

import numpy as np
from typing_extensions import deprecated


def find_density_orientation(
    img: np.ndarray[tuple[int, int, int], np.dtype], voxel_size: Sequence[float] | np.ndarray, cutoff: float = 1
) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]]]:
    """
    Identify axis of point set.

    Args:
        img (3D array): value in x, y, z
        voxel_size (len 3 vector): self explanatory
        cutoff (float): minimum value of value in image to take into account
    Returns:
        3x3 numpy array of eigen vectors and array of eigenvalues normalized to sum up to 1000
    """
    points_l = np.nonzero(np.array(img > cutoff))
    weights = img[points_l]
    if len(weights) < 2:  # pragma: no cover
        raise ValueError("Not enough points to calculate orientation")
    points_l = np.transpose(points_l).astype(np.float64)
    if len(voxel_size) >= 3:
        points_l[:, 0] *= voxel_size[-3]
    points_l[:, 1] *= voxel_size[-2]
    points_l[:, 2] *= voxel_size[-1]
    points = points_l.astype(np.float64)
    weighted_points = points * weights[:, None]
    mean = np.sum(weighted_points, axis=0) / np.sum(weights)
    points_shifted = points - mean
    weighted_points_shifted = points_shifted * weights[:, None]

    cov = np.dot(weighted_points_shifted.transpose(), points_shifted) * 1 / (len(weights) - 1)
    # cov variable is weighted covariance matrix
    values: np.ndarray[tuple[int], np.dtype[np.float64]]
    vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]]
    values, vectors = np.linalg.eigh(cov)
    sorted_values = sorted(((values[i], vectors[:, i]) for i in range(3)), key=lambda y: y[0], reverse=True)
    values = np.array([x[0] for x in sorted_values])
    vectors = np.array([x[1] for x in sorted_values]).T
    w_n = values / np.sum(values) * 1000  # Drawing coordinates
    return vectors, w_n


@deprecated("This function is deprecated", category=FutureWarning)
def get_rotation_parameters(
    isometric_matrix: np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]], float
]:  # pragma: no cover
    """
    If 3x3 isometric matrix is not rotation matrix
    function transform it into rotation matrix
    then calculate rotation axis and angel.

    :param isometric_matrix: 3x3 np.ndarray with determinant equal 1 or -1
    :return: rotation_matrix, rotation axis, rotation angel
    """
    if np.linalg.det(isometric_matrix) < 0:
        isometric_matrix = np.dot(np.diag([-1, 1, 1]), isometric_matrix)
    angel = acos((np.sum(np.diag(isometric_matrix)) - 1) / 2) * 180 / pi
    square_diff = (isometric_matrix - isometric_matrix.T) ** 2
    denominator = sqrt(np.sum(square_diff) / 2)
    x = (isometric_matrix[2, 1] - isometric_matrix[1, 2]) / denominator
    y = (isometric_matrix[0, 2] - isometric_matrix[2, 0]) / denominator
    z = (isometric_matrix[1, 0] - isometric_matrix[0, 1]) / denominator
    return isometric_matrix, np.array((x, y, z)), angel


def density_mass_center(
    image: np.ndarray, voxel_size: Sequence[float] | np.ndarray = (1.0, 1.0, 1.0)
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """
    Args:
        image (np.ndarray): 3d numpy array.
        voxel_size (tuple[float] | np.ndarray | list[float]): size of voxel. Its length should be equal to
            number of image dimensions or number of image dimensions with size bigger than one.

    Returns:
        np.ndarray: mass center coordinates, in order of image axes, scaled by voxel size
    """
    single_dim = tuple(i for i, x in enumerate(image.shape) if x == 1)
    iter_dim = [i for i, x in enumerate(image.shape) if x > 1]
    res = [0] * image.ndim

    if len(voxel_size) != image.ndim:
        if len(voxel_size) != len(iter_dim):
            raise ValueError("Cannot fit voxel size to array")  # pragma: no cover
        voxel_size_array = [0] * image.ndim
        for i, item in enumerate(iter_dim):
            voxel_size_array[item] = voxel_size[i]
    else:
        voxel_size_array = voxel_size

    denominator = float(np.sum(image))
    for i, item in enumerate(iter_dim):
        ax = single_dim + tuple(iter_dim[:i] + iter_dim[i + 1 :])
        m = np.sum(np.sum(image, axis=ax) * np.arange(image.shape[item]))
        res[item] = m / denominator

    return np.array(res) * voxel_size_array


def calculate_density_momentum(
    image: np.ndarray,
    voxel_size: Sequence[float] | np.ndarray | None = None,
    mass_center: Sequence[float] | None = None,
) -> float:
    """Calculate image momentum."""
    if voxel_size is None:
        voxel_size = np.array([1.0, 1.0, 1.0])
    image = image.squeeze()
    if not mass_center:
        mass_center = density_mass_center(image, voxel_size)
    mass_center = np.array(mass_center)
    points = np.transpose(np.nonzero(np.ones(image.shape, dtype=np.uint8))).astype(np.float64)
    for i, v in enumerate(reversed(voxel_size), start=1):
        points[:, -i] *= v
    weights = np.sum((points - mass_center) ** 2, axis=1)
    return float(np.sum(weights * image.flatten()))
