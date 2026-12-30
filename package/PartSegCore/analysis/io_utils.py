import typing
from dataclasses import dataclass, field, replace

import numpy as np
import packaging.version
from numpy import typing as npt
from typing_extensions import deprecated

from PartSegCore.mask_create import MaskProperty
from PartSegCore.project_info import AdditionalLayerDescription, HistoryElement, ProjectInfoBase
from PartSegCore.roi_info import ROIInfo
from PartSegCore.utils import numpy_repr
from PartSegImage import Image

project_version_info = packaging.version.Version("1.1")


@dataclass(frozen=True)
class ProjectTuple(ProjectInfoBase):
    file_path: str
    image: Image
    roi_info: ROIInfo = field(default_factory=lambda: ROIInfo(None))
    additional_layers: dict[str, AdditionalLayerDescription] = field(default_factory=dict)
    mask: npt.NDArray[np.integer | np.bool_] | None = None
    history: list[HistoryElement] = field(default_factory=list)
    algorithm_parameters: dict[str, typing.Any] = field(default_factory=dict)
    errors: str = ""
    points: np.ndarray | None = None

    def get_raw_copy(self) -> "ProjectTuple":
        return ProjectTuple(self.file_path, self.image.substitute(mask=None))

    def is_raw(self) -> bool:
        return self.roi_info.roi is None

    def replace_(self, **kwargs: typing.Any) -> "ProjectTuple":
        return replace(self, **kwargs)

    def is_masked(self) -> bool:
        return self.mask is not None

    def get_raw_mask_copy(self) -> "ProjectTuple":
        return ProjectTuple(file_path=self.file_path, image=self.image.substitute(), mask=self.mask)

    def __repr__(self) -> str:
        return (
            f"ProjectTuple(file_path={self.file_path},\nimage={self.image!r},\n"
            f"segmentation={numpy_repr(self.roi_info.roi)},\nsegmentation_info={self.roi_info!r},\n"
            f"additional_layers={self.additional_layers!r},\nmask={numpy_repr(self.mask)},\n"
            f"history={self.history!r},\nalgorithm_parameters={self.algorithm_parameters},\nerrors={self.errors})"
        )

    @property
    @deprecated("roi is deprecated")
    def roi(self) -> npt.NDArray[np.integer] | None:
        return self.roi_info.roi


class MaskInfo(typing.NamedTuple):
    """
    Structure representing mask data.

    :param str file_path: path to file with mask
    :param np.ndarray mask_array: numpy array with mask information
    """

    file_path: str
    mask_array: npt.NDArray[np.integer | np.bool_]


def create_history_element_from_project(project_info: ProjectTuple, mask_property: MaskProperty) -> HistoryElement:
    return HistoryElement.create(
        roi_info=project_info.roi_info,
        mask=project_info.mask,
        roi_extraction_parameters=project_info.algorithm_parameters,
        mask_property=mask_property,
    )
