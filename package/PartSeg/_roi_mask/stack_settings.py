import dataclasses
import typing
from collections import defaultdict
from copy import copy, deepcopy
from os import path
from pathlib import Path

import numpy as np
from numpy import typing as npt
from qtpy.QtCore import Slot
from qtpy.QtWidgets import QMessageBox

from PartSeg.common_backend.base_settings import BaseSettings
from PartSegCore.algorithm_describe_base import ROIExtractionProfile
from PartSegCore.io_utils import PointsInfo
from PartSegCore.mask.io_functions import MaskProjectTuple, load_metadata
from PartSegCore.project_info import HistoryElement, HistoryProblem
from PartSegCore.roi_info import ROIInfo
from PartSegCore.segmentation.algorithm_base import ROIExtractionResult
from PartSegImage import Image
from PartSegImage.image import minimal_dtype, reduce_array

ScalarT = typing.TypeVar("ScalarT", bound=np.generic)


class StackSettings(BaseSettings):
    load_metadata = staticmethod(load_metadata)
    save_locations_keys: typing.ClassVar[list[str]] = [
        "save_batch",
        "save_components_directory",
        "save_segmentation_directory",
        "open_segmentation_directory",
        "load_image_directory",
        "batch_directory",
        "multiple_open_directory",
    ]

    def __init__(self, json_path: str | Path, profile_name: str = "default") -> None:
        super().__init__(json_path, profile_name)
        self.chosen_components_widget = None
        self.keep_chosen_components = False
        self.components_parameters_dict: dict[int, ROIExtractionProfile | None] = {}

    def set_segmentation_result(self, result: ROIExtractionResult) -> None:
        if (
            result.file_path is not None and result.file_path and result.file_path != self.image.file_path
        ):  # pragma: no cover
            if self._parent is not None:
                # TODO change to non disrupting popup
                QMessageBox().warning(
                    self._parent, "Result file bug", "It looks like one try to set ROI form another file."
                )
            return
        if self._parent and len(result.roi_info.bound_info) == 0:  # pragma: no cover
            QMessageBox.information(
                self._parent,
                "No result",
                "Segmentation contains no component, check parameters, especially chosen channel.",
            )
        if result.info_text and self._parent is not None:  # pragma: no cover
            QMessageBox().information(self._parent, "Algorithm info", result.info_text)
        parameters_dict = defaultdict(lambda: deepcopy(result.parameters))
        self._additional_layers = result.additional_layers
        self.additional_layers_changed.emit()
        self.last_executed_algorithm = result.parameters.algorithm
        self.set_algorithm(f"algorithms.{result.parameters.algorithm}", result.parameters.values)
        self._set_roi_info(result.roi_info, True, [], parameters_dict)
        if result.points is not None:
            self.points = result.points

    @Slot(int)
    def set_keep_chosen_components(self, val: bool) -> None:
        self.keep_chosen_components = val

    def file_save_name(self) -> str:
        return path.splitext(path.basename(self.image.file_path))[0]

    def get_file_names_for_save_result(self, dir_path: str) -> list[str]:
        components = self.chosen_components()
        file_name = self.file_save_name()
        res = []
        for i in components:
            res.extend(
                (
                    path.join(dir_path, f"{file_name}_component{i}.tif"),
                    path.join(dir_path, f"{file_name}_component{i}_mask.tif"),
                )
            )

        return res

    def chosen_components(self) -> list[int]:
        """
        Needs instance of :py:class:`PartSeg.segmentation_mask.main_window.ChosenComponents` on variable
        :py:attr:`chosen_components_widget` (or something implementing its interface).

        :return: list of chosen components
        """
        if self.chosen_components_widget is not None:
            return sorted(self.chosen_components_widget.get_chosen())

        raise RuntimeError("chosen_components_widget do not initialized")  # pragma: no cover

    def component_is_chosen(self, val: int) -> bool:
        """
        Needs instance of :py:class:`PartSeg.segmentation_mask.main_window.ChosenComponents` on variable
        :py:attr:`chosen_components_widget` (or something implementing its interface).

        :param val: component number
        :return: if given component is selected
        """
        if self.chosen_components_widget is not None:
            return self.chosen_components_widget.get_state(val)

        raise RuntimeError("chosen_components_widget do not idealized")  # pragma: no cover

    def components_mask(self) -> np.ndarray[tuple[int], np.dtype[np.uint8]]:
        """
        Needs instance of :py:class:`PartSeg.segmentation_mask.main_window.ChosenComponents` on variable
        :py:attr:`chosen_components_widget` (or something implementing its interface).

        :return: boolean mask if component is selected
        """
        if self.chosen_components_widget is not None:
            return self.chosen_components_widget.get_mask()

        raise RuntimeError("chosen_components_widget do not initialized")  # pragma: no cover

    def get_project_info(self) -> MaskProjectTuple:
        """
        Get all information about current project.

        :return: object with all project details.
        :rtype: MaskProjectTuple
        """
        return MaskProjectTuple(
            file_path=self.image.file_path,
            image=self.image.substitute(),
            mask=self.mask,
            roi_info=self.roi_info,
            selected_components=self.chosen_components(),
            roi_extraction_parameters=copy(self.components_parameters_dict),
            history=self.history[: self.history_index + 1],
            points=self.points,
        )

    def set_project_info(self, data: MaskProjectTuple | PointsInfo) -> None:
        """Set state from loaded mask project or points."""
        if isinstance(data, PointsInfo):
            self.points = data.points
            return
        if isinstance(data.image, Image) and (
            self.image_path != data.image.file_path or self.image_shape != data.image.shape
        ):
            # This line clean segmentation also
            self.image = data.image
        state = self.get_project_info()
        # TODO Remove repetition this and set_segmentation code

        components = sorted(data.roi_info.bound_info)
        for i in components:
            _skip = data.roi_extraction_parameters[int(i)]
        self.mask = data.mask
        if self.keep_chosen_components:
            if not self.compare_history(data.history) and self.chosen_components():
                raise HistoryProblem("Incompatible history")
            state2 = self.transform_state(
                state,
                data.roi_info,
                data.roi_extraction_parameters,
                data.selected_components,
                self.keep_chosen_components,
            )
            self.roi = state2.roi_info
            self.chosen_components_widget.set_chosen(state2.selected_components)

            self.components_parameters_dict = state2.roi_extraction_parameters
        else:
            self.set_history(data.history)
            self.roi = data.roi_info
            self.chosen_components_widget.set_chosen(data.selected_components)

            self.components_parameters_dict = data.roi_extraction_parameters

    @staticmethod
    def _clip_data_array(
        mask_array: npt.NDArray[np.integer | np.bool_], data_array: npt.NDArray[ScalarT]
    ) -> npt.NDArray[ScalarT]:
        """
        From `data_array` fet only information masked with `mask_array`.

        :param np.ndarray mask_array: masking array
        :param np.ndarray data_array: data array
        :return: array with selected data
        :rtype: np.ndarray
        """
        res = np.copy(data_array)
        res[mask_array == 0] = 0
        return res

    @classmethod
    def transform_state(
        cls,
        state: MaskProjectTuple,
        new_roi_info: ROIInfo,
        new_roi_extraction_parameters: dict[int, ROIExtractionProfile | None],
        list_of_components: list[int],
        save_chosen: bool = True,
    ) -> MaskProjectTuple:
        """

        :param MaskProjectTuple state: state to be transformed
        :param ROIInfo new_roi_info: roi description
        :param dict[int, typing.Optional[ROIExtractionProfile]] new_roi_extraction_parameters:
            Parameters used to extract roi
        :param list[int] list_of_components: list of components from new_roi which should be selected
        :param bool save_chosen: if save currently selected components
        :return: new state
        """
        # TODO Refactor
        new_roi_info = new_roi_info.fit_to_image(state.image)
        if not save_chosen or state.roi_info.roi is None or len(state.selected_components) == 0:
            return dataclasses.replace(
                state,
                roi_info=new_roi_info,
                selected_components=list_of_components,
                roi_extraction_parameters={i: new_roi_extraction_parameters[i] for i in new_roi_info.bound_info},
            )
        if list_of_components is None:
            list_of_components = []
        if new_roi_extraction_parameters is None:
            new_roi_extraction_parameters = defaultdict(lambda: None)
        segmentation_count = len(state.roi_info.bound_info)
        new_segmentation_count = len(new_roi_info.bound_info)
        segmentation_dtype = minimal_dtype(segmentation_count + new_segmentation_count)
        roi_base = reduce_array(state.roi_info.roi, state.selected_components, dtype=segmentation_dtype)
        annotation_base = {
            i: state.roi_info.annotations.get(x) for i, x in enumerate(state.selected_components, start=1)
        }
        alternative_base = {
            name: cls._clip_data_array(roi_base, array) for name, array in state.roi_info.alternative.items()
        }
        components_parameters_dict = {
            i: state.roi_extraction_parameters[val] for i, val in enumerate(sorted(state.selected_components), 1)
        }

        base_chose = list(annotation_base.keys())

        if new_segmentation_count == 0:
            return dataclasses.replace(
                state,
                roi_info=ROIInfo(roi=roi_base, annotations=annotation_base, alternative=alternative_base),
                selected_components=base_chose,
                roi_extraction_parameters=components_parameters_dict,
            )

        new_segmentation = np.copy(new_roi_info.roi)
        new_segmentation[roi_base > 0] = 0
        left_component_list = np.unique(new_segmentation.flat)
        if left_component_list[0] == 0:
            left_component_list = left_component_list[1:]
        new_segmentation = reduce_array(new_segmentation, dtype=segmentation_dtype)
        roi_base[new_segmentation > 0] = new_segmentation[new_segmentation > 0] + len(base_chose)
        for name, array in new_roi_info.alternative.items():
            if name in alternative_base:
                alternative_base[name][new_segmentation > 0] = array[new_segmentation > 0]
            else:
                alternative_base[name] = cls._clip_data_array(new_segmentation, array)
        for i, el in enumerate(left_component_list, start=len(base_chose) + 1):
            annotation_base[i] = new_roi_info.annotations.get(el)
            if el in list_of_components:
                base_chose.append(i)
            components_parameters_dict[i] = new_roi_extraction_parameters[el]

        roi_info = ROIInfo(roi=roi_base, annotations=annotation_base, alternative=alternative_base)

        return dataclasses.replace(
            state,
            roi_info=roi_info,
            selected_components=base_chose,
            roi_extraction_parameters=components_parameters_dict,
        )

    def compare_history(self, history: list[HistoryElement]) -> bool:
        # TODO check dict comparison
        if len(history) != self.history_size():
            return False
        return not any(
            el2.mask_property != el1.mask_property or el2.roi_extraction_parameters != el1.roi_extraction_parameters
            for el1, el2 in zip(self.history, history, strict=True)
        )

    def _set_roi_info(
        self,
        new_roi_info: ROIInfo,
        save_chosen: bool = True,
        list_of_components: list[int] | None = None,
        segmentation_parameters: dict[int, ROIExtractionProfile | None] | None = None,
    ) -> None:
        if list_of_components is None:
            list_of_components = []
        if segmentation_parameters is None:
            segmentation_parameters = defaultdict(lambda: None)
        state = self.get_project_info()
        try:
            new_roi_info = new_roi_info.fit_to_image(self.image)
        except ValueError as e:
            raise ValueError("ROI do not fit to image") from e
        if save_chosen:
            state2 = self.transform_state(state, new_roi_info, segmentation_parameters, list_of_components, save_chosen)
            self.roi = state2.roi_info
            self.chosen_components_widget.set_chosen(state2.selected_components)
            self.components_parameters_dict = state2.roi_extraction_parameters
        else:
            self.roi = new_roi_info
            self.chosen_components_widget.set_chosen(list_of_components)
            self.components_parameters_dict = segmentation_parameters

    def post_roi_set(self) -> None:
        if self.chosen_components_widget is not None:
            prev = self.chosen_components_widget.blockSignals(True)
            try:
                self.chosen_components_widget.set_components(self.roi_info.bound_info.keys(), [])
            finally:
                self.chosen_components_widget.blockSignals(prev)


def get_mask(
    segmentation: npt.NDArray[np.integer] | None, mask: npt.NDArray[np.integer | np.bool_] | None, selected: list[int]
) -> npt.NDArray[np.integer | np.bool_] | None:
    """
    Calculate mask base on segmentation, current mask and list of chosen components.
    Its exclude selected components from mask.

    :param typing.Optional[np.ndarray] segmentation: segmentation array
    :param typing.Optional[np.ndarray] mask: current mask
    :param typing.List[int] selected: list of selected components which should be masked as non segmentation area
    :return: new mask
    :rtype: typing.Optional[np.ndarray]
    """
    if segmentation is None or len(selected) == 0:
        return mask
    segmentation = reduce_array(segmentation, selected)
    if mask is None:
        resp = np.ones(segmentation.shape, dtype=np.uint8)
    else:
        resp = np.copy(mask)
    resp[segmentation > 0] = 0
    return resp
