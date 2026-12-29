import numpy as np
import pytest

from PartSegCore.algorithm_describe_base import base_model_to_algorithm_property
from PartSegCore.segmentation import ROIExtractionAlgorithm
from PartSegCore.segmentation.algorithm_base import ROIExtractionResult, SegmentationLimitException
from PartSegCore.segmentation.mu_mid_point import MuMidSelection
from PartSegCore.segmentation.restartable_segmentation_algorithms import (
    LowerThresholdMultiScaleOpening,
    UpperThresholdMultiScaleOpening,
    remove_object_touching_border,
)
from PartSegCore.segmentation.restartable_segmentation_algorithms import (
    final_algorithm_list as restartable_list,
)
from PartSegCore.segmentation.segmentation_algorithm import (
    CellFromNucleusFlow,
    ThresholdFlowAlgorithm,
)
from PartSegCore.segmentation.segmentation_algorithm import final_algorithm_list as algorithm_list
from PartSegCore.segmentation.utils import close_small_holes
from PartSegImage import Image


def empty(*_):
    """Empty function to pass as a callback."""


@pytest.fixture(autouse=True)
def _fix_threshold_flow(monkeypatch):
    values = ThresholdFlowAlgorithm.get_default_values()
    values.threshold.values.core_threshold.values.threshold = 10
    values.threshold.values.base_threshold.values.threshold = 5

    def _param(self):
        return values

    monkeypatch.setattr(ThresholdFlowAlgorithm, "get_default_values", _param)

    values2 = CellFromNucleusFlow.get_default_values()
    values2.nucleus_threshold.values.threshold = 10
    values2.cell_threshold.values.threshold = 5

    def _param2(self):
        return values2

    monkeypatch.setattr(CellFromNucleusFlow, "get_default_values", _param2)


@pytest.mark.parametrize("algorithm", restartable_list + algorithm_list)
@pytest.mark.parametrize("masking", [True, False])
def test_segmentation_algorithm(image, algorithm: type[ROIExtractionAlgorithm], masking):
    assert algorithm.support_z() is True
    assert algorithm.support_time() is False
    assert isinstance(algorithm.get_steps_num(), int)
    instance = algorithm()
    instance.set_image(image)
    if masking:
        instance.set_mask(image.get_channel(0) > 0)
    if instance.__new_style__:
        # FIXME when migrate whole code
        instance.set_parameters(instance.get_default_values())
    else:
        instance.set_parameters(**instance.get_default_values())
    if not masking and "Need mask" in base_model_to_algorithm_property(instance.__argument_class__):
        with pytest.raises(SegmentationLimitException):
            instance.calculation_run(empty)
    else:
        res = instance.calculation_run(empty)
        assert isinstance(instance.get_info_text(), str)
        assert isinstance(res, ROIExtractionResult)
    instance.clean()


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [np.uint8, bool])
def test_close_small_holes(ndim, dtype):
    data = np.zeros((10,) * ndim, dtype=dtype)
    data[(slice(1, -1),) * ndim] = 1
    copy = data.copy()
    data[(slice(3, -3),) * ndim] = 0
    res = close_small_holes(data, 5**2)
    assert np.all(res == copy)


@pytest.mark.parametrize("algorithm", [LowerThresholdMultiScaleOpening, UpperThresholdMultiScaleOpening])
@pytest.mark.parametrize("mu_mid", list(MuMidSelection.__register__))
def test_multiscale_opening_without_sprawl_area(algorithm, mu_mid):
    """Core components fill the whole area above base threshold."""
    data = np.zeros((10, 30, 30), dtype=np.uint8)
    data[2:-2, 5:-5, 5:-5] = 100
    expected = data > 0
    thresholds = {"core_threshold": 60, "base_threshold": 20}
    if algorithm is UpperThresholdMultiScaleOpening:
        data = 100 - data
        thresholds = {"core_threshold": 40, "base_threshold": 80}
    instance = algorithm()
    instance.set_image(Image(data, spacing=(10**-7,) * 3, axes_order="ZYX"))
    parameters = algorithm.__argument_class__(
        minimum_size=5,
        mu_mid={"name": mu_mid, "values": MuMidSelection[mu_mid].get_default_values()},
        threshold={
            "name": "Base/Core",
            "values": {name: {"name": "Manual", "values": {"threshold": value}} for name, value in thresholds.items()},
        },
    )
    instance.set_parameters(parameters)
    result = instance.calculation_run(empty)
    np.testing.assert_array_equal(np.squeeze(result.roi), expected)


def test_remove_object_touching_border():
    data = np.zeros((10, 10), dtype=np.uint8)
    data[3:-3, 3:-3] = 1
    res = remove_object_touching_border(data)
    assert np.all(res == data)

    res = remove_object_touching_border(np.reshape(data, (1, 10, 10)))
    assert np.all(res == np.reshape(data, (1, 10, 10)))

    new_data = np.copy(data)
    new_data[:2] = 2

    res = remove_object_touching_border(new_data)
    assert np.all(res == data)

    res = remove_object_touching_border(np.reshape(new_data, (1, 10, 10)))
    assert np.all(res == np.reshape(data, (1, 10, 10)))
