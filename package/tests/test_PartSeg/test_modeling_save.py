import dataclasses

import h5py
import numpy as np
import pytest

from PartSeg.plugins.modeling_save import SaveModeling
from PartSegCore.analysis import ProjectTuple
from PartSegCore.roi_info import ROIInfo
from PartSegCore.universal_const import Units
from PartSegImage import Image


@pytest.fixture
def project():
    data = np.arange(1, 20 * 30 * 40 + 1, dtype=np.uint16).reshape((20, 30, 40))
    roi = np.zeros(data.shape, dtype=np.uint8)
    # ROI touches lower border in Z, and is closer than margin to upper border in Y
    roi[0:5, 10:28, 10:15] = 1
    roi[0:5, 10:28, 18:25] = 2
    image = Image(data, spacing=(1, 1, 1), axes_order="ZYX")
    return ProjectTuple(file_path="test.tif", image=image, roi_info=ROIInfo(roi).fit_to_image(image))


# three pixels of margin around ROI, limited to the image size
CLIPPED = (slice(0, 8), slice(7, 30), slice(7, 28))


def _parameters(clip):
    return {"channel": 0, "clip": clip, "reverse": False, "units": Units.nm}


def _check_saved(path, project, area):
    image = project.image.get_channel(0)[0][area]
    roi = project.roi_info.roi.reshape(project.image.get_channel(0)[0].shape)[area]
    np.testing.assert_array_equal(np.load(path / "segmentation.npy").reshape(roi.shape), roi)
    for name, selected in (("density", roi > 0), ("density_comp1", roi == 1), ("density_comp2", roi == 2)):
        with h5py.File(path / f"{name}.cmap", "r") as f:
            np.testing.assert_array_equal(f["Chimera/image1/data_zyx"][:], np.where(selected, image, 0))


@pytest.mark.parametrize(("clip", "area"), [(True, CLIPPED), (False, ...)])
@pytest.mark.parametrize("mask_axes", [None, "TZYX", "ZYX"])
def test_save_modeling(tmp_path, project, clip, area, mask_axes):
    if mask_axes is not None:
        mask = np.ones(project.roi_info.roi.shape, dtype=np.uint8)
        project = dataclasses.replace(project, mask=mask[0] if mask_axes == "ZYX" else mask)
    SaveModeling.save(tmp_path / "res", project, _parameters(clip))
    _check_saved(tmp_path / "res", project, area)


def test_save_modeling_clip_roi_without_time_axis(tmp_path, project):
    project = dataclasses.replace(project, roi_info=ROIInfo(project.roi_info.roi[0]))
    SaveModeling.save(tmp_path / "res", project, _parameters(True))
    _check_saved(tmp_path / "res", project, CLIPPED)


def test_save_modeling_clip_2d(tmp_path, image2d):
    roi_info = ROIInfo((image2d.get_channel(0) > 0).astype(np.uint8))
    project = ProjectTuple(file_path="test.tif", image=image2d, roi_info=roi_info)
    SaveModeling.save(tmp_path / "res", project, _parameters(True))
    assert np.load(tmp_path / "res" / "segmentation.npy").shape == (1, 1, 13, 20)
    with h5py.File(tmp_path / "res" / "density.cmap", "r") as f:
        assert f["Chimera/image1/data_zyx"].shape == (1, 13, 20)
