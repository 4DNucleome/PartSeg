import numpy as np
import pytest

from PartSegCore.analysis.io_utils import ProjectTuple
from PartSegCore.autofit import get_rotation_parameters
from PartSegCore.mask.io_functions import MaskProjectTuple
from PartSegCore.utils import ProfileDict


def test_get_rotation_parameters_deprecated():
    with pytest.warns(FutureWarning, match="This function is deprecated") as record:
        get_rotation_parameters(np.eye(3))
    assert record[0].filename == __file__


def test_profile_dict_filter_data_deprecated():
    with pytest.warns(FutureWarning, match="Deprecated, use pop errors instead") as record:
        ProfileDict().filter_data()
    assert record[0].filename == __file__


def test_project_tuple_roi_deprecated(image):
    project = ProjectTuple(file_path="", image=image)
    with pytest.deprecated_call(match="roi is deprecated") as record:
        assert project.roi is None
    assert record[0].filename == __file__


def test_mask_project_tuple_roi_deprecated(image):
    project = MaskProjectTuple(file_path="", image=image)
    with pytest.deprecated_call(match="roi is deprecated") as record:
        assert project.roi is None
    assert record[0].filename == __file__
