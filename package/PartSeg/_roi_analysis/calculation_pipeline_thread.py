import numpy as np
from numpy import typing as npt
from qtpy.QtCore import QObject

from PartSeg.common_backend.progress_thread import ProgressTread
from PartSegCore.analysis.analysis_utils import SegmentationPipeline
from PartSegCore.analysis.calculate_pipeline import PipelineResult, calculate_pipeline
from PartSegImage import Image


class CalculatePipelineThread(ProgressTread):
    result: PipelineResult | None

    def __init__(
        self,
        image: Image,
        mask: npt.NDArray[np.integer | np.bool_] | None,
        pipeline: SegmentationPipeline,
        parent: QObject | None = None,
    ) -> None:
        """Class for running the segmentation pipeline in a separate thread.

        :param image: Image to process
        :param mask: Mask to use for segmentation if None whole image is used
        :param pipeline: Segmentation pipeline to use
        :param parent: Parent widget
        """
        super().__init__(parent=parent)
        self.image = image
        self.mask = mask
        self.pipeline = pipeline
        self.result = None

    def run(self) -> None:
        try:
            self.result = calculate_pipeline(
                image=self.image, mask=self.mask, pipeline=self.pipeline, report_fun=self.info_function
            )
        except Exception as e:  # pylint: disable=broad-except
            self.error_signal.emit(e)
