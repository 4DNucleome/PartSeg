from collections.abc import Callable, Iterable, Sequence
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt
import SimpleITK as sitk
from local_migrator import register_class


@register_class
class RadiusType(Enum):
    """
    If operation should be performed and if on each layer separately on globally.
    """

    NO = 0  #: No operation
    R2D = 1  #: operation in each layer separately
    R3D = 2  #: operation on whole stack

    def __str__(self) -> str:
        return ["No", "2d", "3d"][self.value]


@register_class
class NoiseFilterType(Enum):
    No = 0
    Gauss = 1
    Median = 2
    Bilateral = 3

    def __str__(self) -> str:
        return self.name


def _generic_image_operation(
    image: np.ndarray, radius: float | Sequence[float], fun: Callable[[sitk.Image, Any], sitk.Image], layer: bool
) -> np.ndarray:
    if image.ndim == 3 and image.shape[0] == 1:
        layer = True
    if image.ndim == 2:
        layer = False
    if image.dtype == bool:
        image = image.astype(np.uint8)
    if isinstance(radius, (list, tuple)):
        radius = list(reversed(radius))
    if not layer and image.ndim <= 3:
        return sitk.GetArrayFromImage(fun(sitk.GetImageFromArray(image), radius))
    return _generic_image_operations_recurse(np.copy(image), radius, fun, layer)


def _generic_image_operations_recurse(
    image: np.ndarray, radius: float | Sequence[float], fun: Callable[[sitk.Image, Any], sitk.Image], layer: bool
) -> np.ndarray:
    if (not layer and image.ndim == 3) or image.ndim == 2:
        return sitk.GetArrayFromImage(fun(sitk.GetImageFromArray(image), radius))

    for layer_data in image:
        layer_data[...] = _generic_image_operations_recurse(layer_data, radius, fun, layer)
    return image


def gaussian(image: np.ndarray, radius: float | Sequence[float], layer: bool = True) -> np.ndarray:
    """
    Gaussian blur of image.

    :param np.ndarray image: image to apply gaussian filter
    :param float radius: radius for gaussian kernel
    :param bool layer: if operation should be run on each layer separately
    :return: image after blur
    """
    return _generic_image_operation(image, radius, sitk.DiscreteGaussian, layer)


def bilateral(image: np.ndarray, radius: float | Sequence[float], layer: bool = True) -> np.ndarray:
    """
    Gaussian blur of image.

    :param np.ndarray image: image to apply gaussian filter
    :param float radius: radius for gaussian kernel
    :param bool layer: if operation should be run on each layer separately
    :return: image after filtering
    """
    return _generic_image_operation(image, radius, sitk.Bilateral, layer)


def median(image: np.ndarray, radius: int | Sequence[int], layer: bool = True) -> np.ndarray:
    """
    Median blur of image.

    :param np.ndarray image: image to apply median filter
    :param float radius: radius for median kernel
    :param bool layer: if operation should be run on each layer separately
    :return: image after filtering
    """
    if not isinstance(radius, Iterable):
        radius = [radius] * min(image.ndim, 2 if layer else 3)
    return _generic_image_operation(image, radius, sitk.Median, layer)


def dilate(image: np.ndarray, radius: int | Sequence[int], layer: bool = True) -> np.ndarray:
    """
    Dilate of image.

    :param image: image to apply dilation
    :param radius: dilation radius
    :param layer: if operation should be run on each layer separately
    :return: image after dilation
    """
    return _generic_image_operation(image, radius, sitk.GrayscaleDilate, layer)


def apply_filter(filter_type: NoiseFilterType, image: np.ndarray, radius: float, layer: bool = True) -> np.ndarray:
    """
    Apply operation selected by filter type to image.

    :param NoiseFilterType filter_type: type of filter. For types other than Gauss and Median image is not changed
    :param np.ndarray image: image to apply filter
    :param float radius: radius of filter. For Median it is truncated to integer
    :param bool layer: if operation should be run on each layer separately
    :return: image after operation
    :rtype: np.ndarray
    """
    if filter_type == NoiseFilterType.Gauss:
        return gaussian(image, radius, layer)
    if filter_type == NoiseFilterType.Median:
        return median(image, int(radius), layer)
    return image


def erode(image: np.ndarray, radius: int | Sequence[int], layer: bool = True) -> np.ndarray:
    """
    Erosion of image.

    :param image: image to apply erosion
    :param radius: erosion radius
    :param layer: if operation should be run on each layer separately
    :return: image after erosion
    """
    return _generic_image_operation(image, radius, sitk.GrayscaleErode, layer)


def to_binary_image(image: np.ndarray) -> npt.NDArray[np.uint8]:
    """Convert image to binary. All positive values are set to 1."""
    return np.array(image > 0).astype(np.uint8)
