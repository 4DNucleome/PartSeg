from collections import defaultdict
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from PartSegCore.utils import numpy_repr
from PartSegCore_compiled_backend.utils import calc_bounds
from PartSegImage.image import Image, minimal_dtype


class BoundInfo(NamedTuple):
    """
    Information about bounding box.
    """

    lower: np.ndarray[tuple[int], np.dtype[np.integer]]
    upper: np.ndarray[tuple[int], np.dtype[np.integer]]

    def box_size(self) -> np.ndarray[tuple[int], np.dtype[np.integer]]:
        """Size of bounding box."""
        return self.upper - self.lower + 1

    def get_slices(self, margin: int = 0) -> list[slice]:
        return [slice(max(x - margin, 0), y + 1 + margin) for x, y in zip(self.lower, self.upper, strict=True)]

    def del_dim(self, axis: int) -> "BoundInfo":
        return BoundInfo(np.delete(self.lower, axis), np.delete(self.upper, axis))

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(lower={list(self.lower)}, upper={list(self.upper)})"


class ROIInfo:
    """
    Object to storage meta information about given segmentation.
    Segmentation array is only referenced, not copied.

    :ivar numpy.ndarray ~.roi: reference to segmentation
    :ivar Dict[int,BoundInfo] bound_info: mapping from component number to bounding box
    :ivar numpy.ndarray sizes: array with sizes of components
    :ivar Dict[int, Any] annotations: annotations of roi
    :ivar Dict[str, np.ndarray] alternative: alternative representation of roi
    """

    def __init__(
        self,
        roi: npt.NDArray[np.integer] | None,
        annotations: Mapping[int, Any] | None = None,
        alternative: dict[str, np.ndarray] | None = None,
    ) -> None:
        annotations = {} if annotations is None else annotations
        self.annotations = {int(k): v for k, v in annotations.items()}
        self.alternative = {} if alternative is None else alternative
        if roi is None:
            self.roi: npt.NDArray[np.integer] | None = None
            self.bound_info: dict[int, BoundInfo] = {}
            self.sizes: np.ndarray[tuple[int], np.dtype[np.integer]] | list[int] = []
            return
        max_val = np.max(roi)
        dtype = minimal_dtype(max_val)
        roi = roi.astype(dtype)
        self.roi = roi
        self.bound_info = self.calc_bounds(roi)
        self.sizes = np.bincount(roi.flat)
        self._alternative_component_size: dict[str, int] = {}

    def fit_to_image(self, image: Image) -> "ROIInfo":
        if self.roi is None:
            return ROIInfo(self.roi, self.annotations, self.alternative)
        roi = image.fit_array_to_image(self.roi)
        alternatives = {k: image.fit_array_to_image(v) for k, v in self.alternative.items()}
        return ROIInfo(roi, self.annotations, alternatives)

    def get_components_num(self, name: str) -> int:
        """
        Get the number of components for a given representation.

        Args:
            name (str): Name of the representation. Use "ROI" for the main ROI,
                       or the name of an alternative representation.

        Returns:
            int: Maximum component number in the specified representation.
        """
        if name == "ROI" or name not in self.alternative:
            return max(self.bound_info)
        if name not in self._alternative_component_size:
            self._alternative_component_size[name] = np.max(self.alternative[name])
        return self._alternative_component_size[name]

    def __str__(self) -> str:
        return f"ROIInfo; components: {len(self.bound_info)}, sizes: {self.sizes}"

    def __repr__(self) -> str:
        return f"ROIInfo(roi={numpy_repr(self.roi)}, bound_info={self.bound_info}, sizes={self.sizes!r})"

    @staticmethod
    def calc_bounds(roi: npt.NDArray[np.integer]) -> dict[int, BoundInfo]:
        """
        Calculate bounding boxes components.

        :param np.ndarray roi: array for which bounds boxes should be calculated
        :return: mapping component number to bounding box
        :rtype: Dict[int, BoundInfo]
        """
        try:
            min_bounds, max_bounds = calc_bounds(roi)
            return {
                num: BoundInfo(lower=lower, upper=upper)
                for num, (lower, upper) in enumerate(zip(min_bounds, max_bounds, strict=True))
                if num != 0 and upper[0] != -1
            }
        except KeyError:
            bound_info = {}
            points = np.nonzero(roi)
            comp_num = roi[points]
            point_dict = defaultdict(list)
            for num, point in zip(comp_num, np.transpose(points), strict=True):
                point_dict[num].append(point)
            for num, points_for_num in point_dict.items():
                lower = np.min(points_for_num, 0)
                upper = np.max(points_for_num, 0)
                bound_info[num] = BoundInfo(lower=lower, upper=upper)
            return bound_info
