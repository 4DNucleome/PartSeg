# pylint: disable=no-self-use

import itertools
import os
import sys
from functools import partial, reduce
from math import isclose, pi
from operator import eq, lt
from unittest.mock import MagicMock

import numpy as np
import numpy.testing as npt
import pytest
from sympy import symbols

from PartSegCore.algorithm_describe_base import ROIExtractionProfile
from PartSegCore.analysis import load_metadata
from PartSegCore.analysis.measurement_base import AreaType, Leaf, MeasurementEntry, Node, PerComponent
from PartSegCore.analysis.measurement_calculation import (
    HARALIC_FEATURES,
    MEASUREMENT_DICT,
    ColocalizationMeasurement,
    ComponentsInfo,
    ComponentsNumber,
    CorrelationEnum,
    Diameter,
    DistanceMaskROI,
    DistancePoint,
    DistanceROIROI,
    FirstPrincipalAxisLength,
    Haralick,
    MaximumPixelBrightness,
    MeanPixelBrightness,
    MeasurementProfile,
    MeasurementResult,
    MedianPixelBrightness,
    MinimumPixelBrightness,
    Moment,
    PixelBrightnessSum,
    RimPixelBrightnessSum,
    RimVolume,
    ROINeighbourhoodROI,
    SecondPrincipalAxisLength,
    Sphericity,
    SplitOnPartPixelBrightnessSum,
    SplitOnPartVolume,
    StandardDeviationOfPixelBrightness,
    Surface,
    ThirdPrincipalAxisLength,
    Volume,
    Voxels,
    _rescale_image,
)
from PartSegCore.autofit import density_mass_center
from PartSegCore.roi_info import ROIInfo
from PartSegCore.segmentation.restartable_segmentation_algorithms import LowerThresholdAlgorithm
from PartSegCore.universal_const import UNIT_SCALE, Units
from PartSegCore.utils import BaseModel
from PartSegImage import Channel, Image


def get_cube_array():
    data = np.zeros((1, 50, 100, 100), dtype=np.uint16)
    data[0, 10:40, 20:80, 20:80] = 50
    data[0, 15:35, 30:70, 30:70] = 70
    return data


def get_cube_image():
    return Image(get_cube_array(), spacing=(100, 50, 50), file_path="", axes_order="TZYX")


@pytest.fixture(name="cube_image")
def cube_image_fixture():
    return get_cube_image()


def get_square_image():
    return Image(get_cube_array()[:, 25:26], spacing=(100, 50, 50), file_path="", axes_order="TZYX")


@pytest.fixture(name="square_image")
def square_image_fixture():
    return get_square_image()


def get_two_components_array():
    data = np.zeros((1, 20, 30, 60), dtype=np.uint16)
    data[0, 3:-3, 2:-2, 2:19] = 60
    data[0, 3:-3, 2:-2, 22:-2] = 50
    return data


def get_two_components_image():
    return Image(get_two_components_array(), spacing=(100, 50, 50), file_path="", axes_order="TZYX")


def get_two_component_mask():
    mask = np.zeros(get_two_components_image().get_channel(0).shape[1:], dtype=np.uint8)
    mask[3:-3, 2:-2, 2:-2] = 1
    return mask


class TestLeaf:
    def test_channel_calc(self, monkeypatch):
        class SampleModel(BaseModel):
            value: int = 1
            ch: Channel = 1

        mock = MagicMock()
        mock.__new_style__ = True
        mock.__argument_class__ = BaseModel
        mock.get_fields = MagicMock(return_value=[])
        leaf = Leaf(name="aa")
        assert leaf.get_channel_num({"aa": mock}) == set()
        leaf = Leaf(name="aa", channel=Channel(1))
        assert leaf.get_channel_num({"aa": mock}) == {Channel(1)}

        mock.__argument_class__ = SampleModel
        leaf = Leaf(name="aa", parameters={"value": 15, "ch": 3})
        assert leaf.get_channel_num({"aa": mock}) == {Channel(3)}
        leaf = Leaf(name="aa", parameters={"value": 15, "ch": 3}, channel=Channel(1))
        assert leaf.get_channel_num({"aa": mock}) == {Channel(1), Channel(3)}

    def test_is_per_component(self):
        assert Leaf(name="aa", per_component=PerComponent.Yes).is_per_component()
        assert Leaf(name="aa", per_component=PerComponent.Per_Mask_component).is_per_component()
        assert not Leaf(name="aa", per_component=PerComponent.No).is_per_component()
        assert not Leaf(name="aa", per_component=PerComponent.Mean).is_per_component()

    def test_pretty_print(self, monkeypatch):
        mock = MagicMock()
        mock.get_fields = MagicMock(return_value=[])
        leaf = Leaf(name="aa")
        text = leaf.pretty_print({"aa": mock})
        assert "ROI" not in text
        assert "Mask" not in text
        assert "per component" not in text
        assert "mean component" not in text
        assert "to the power" not in text
        assert "per component" in Leaf(name="aa", per_component=PerComponent.Yes).pretty_print({"aa": mock})
        assert "mean component" in Leaf(name="aa", per_component=PerComponent.Mean).pretty_print({"aa": mock})
        assert "to the power" not in Leaf(name="aa", power=1).pretty_print({"aa": mock})
        assert "to the power 2" in Leaf(name="aa", power=2).pretty_print({"aa": mock})
        assert "per mask component" in Leaf(name="aa", per_component=PerComponent.Per_Mask_component).pretty_print(
            {"aa": mock}
        )
        monkeypatch.setattr(mock, "__module__", "PartSegCore.test")
        assert Leaf(name="aa").pretty_print({"aa": mock})[0] != "["
        monkeypatch.setattr(mock, "__module__", "PartSegPlugin.submodule")
        assert Leaf(name="aa").pretty_print({"aa": mock}).startswith("[PartSegPlugin]")
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(mock, "__module__", "plugins.PartSegPlugin.submodule")
        assert Leaf(name="aa").pretty_print({"aa": mock}).startswith("[PartSegPlugin]")

    def test_per_mask_component_create(self):
        with pytest.raises(ValueError, match="Per_Mask_component can be used only with ROI area"):
            Leaf(name="aa", per_component=PerComponent.Per_Mask_component, area=AreaType.Mask)

        leaf = Leaf(name="aa")
        with pytest.raises(ValueError, match="Per_Mask_component can be used only with ROI area"):
            leaf.replace_(per_component=PerComponent.Per_Mask_component, area=AreaType.Mask)


class TestDiameter:
    def test_parameters(self):
        assert Diameter.get_units(3) == symbols("{}")
        assert Diameter.get_units(2) == symbols("{}")
        assert Diameter.need_channel() is False
        leaf = Diameter.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self, cube_image):
        mask1 = cube_image.get_channel(0)[0] > 40
        mask2 = cube_image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert Diameter.calculate_property(mask1, cube_image.spacing, 1) == np.sqrt(
            2 * (50 * 59) ** 2 + (100 * 29) ** 2
        )
        assert Diameter.calculate_property(mask2, cube_image.spacing, 1) == np.sqrt(
            2 * (50 * 39) ** 2 + (100 * 19) ** 2
        )
        assert Diameter.calculate_property(mask3, cube_image.spacing, 1) == np.sqrt(
            2 * (50 * 59) ** 2 + (100 * 29) ** 2
        )

    def test_square(self, square_image):
        mask1 = square_image.get_channel(0)[0] > 40
        mask2 = square_image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert Diameter.calculate_property(mask1, square_image.spacing, 1) == np.sqrt(2 * (50 * 59) ** 2)
        assert Diameter.calculate_property(mask2, square_image.spacing, 1) == np.sqrt(2 * (50 * 39) ** 2)
        assert Diameter.calculate_property(mask3, square_image.spacing, 1) == np.sqrt(2 * (50 * 59) ** 2)

    def test_scale(self):
        image = get_cube_image()
        mask1 = image.get_channel(0)[0] > 40
        assert isclose(
            Diameter.calculate_property(mask1, image.spacing, 2), 2 * np.sqrt(2 * (50 * 59) ** 2 + (100 * 29) ** 2)
        )
        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        assert isclose(Diameter.calculate_property(mask1, image.spacing, 2), 2 * np.sqrt(2 * (50 * 59) ** 2))

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0)[0] > 80
        assert Diameter.calculate_property(mask, image.spacing, 1) == 0


class TestPixelBrightnessSum:
    def test_parameters(self):
        assert PixelBrightnessSum.get_units(3) == symbols("Pixel_brightness")
        assert PixelBrightnessSum.get_units(2) == symbols("Pixel_brightness")
        assert PixelBrightnessSum.need_channel() is True
        leaf = PixelBrightnessSum.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert (
            PixelBrightnessSum.calculate_property(mask1, image.get_channel(0)) == 30 * 60 * 60 * 50 + 20 * 40 * 40 * 20
        )
        assert PixelBrightnessSum.calculate_property(mask2, image.get_channel(0)) == 20 * 40 * 40 * 70
        assert PixelBrightnessSum.calculate_property(mask3, image.get_channel(0)) == (30 * 60 * 60 - 20 * 40 * 40) * 50

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert PixelBrightnessSum.calculate_property(mask1, image.get_channel(0)) == 60**2 * 50 + 40 * 40 * 20

        assert PixelBrightnessSum.calculate_property(mask2, image.get_channel(0)) == 40**2 * 70

        assert PixelBrightnessSum.calculate_property(mask3, image.get_channel(0)) == (60**2 - 40**2) * 50

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0) > 80
        assert PixelBrightnessSum.calculate_property(mask, image.get_channel(0)) == 0


class TestVolume:
    def test_parameters(self):
        assert Volume.get_units(3) == symbols("{}") ** 3
        assert Volume.get_units(2) == symbols("{}") ** 2
        assert Volume.need_channel() is False
        leaf = Volume.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert Volume.calculate_property(mask1, image.spacing, 1) == (100 * 30) * (50 * 60) * (50 * 60)
        assert Volume.calculate_property(mask2, image.spacing, 1) == (100 * 20) * (50 * 40) * (50 * 40)
        assert Volume.calculate_property(mask3, image.spacing, 1) == (100 * 30) * (50 * 60) * (50 * 60) - (100 * 20) * (
            50 * 40
        ) * (50 * 40)

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert Volume.calculate_property(mask1, image.spacing, 1) == (50 * 60) * (50 * 60)
        assert Volume.calculate_property(mask2, image.spacing, 1) == (50 * 40) * (50 * 40)
        assert Volume.calculate_property(mask3, image.spacing, 1) == (50 * 60) * (50 * 60) - (50 * 40) * (50 * 40)

    def test_scale(self):
        image = get_cube_image()
        mask1 = image.get_channel(0) > 40
        assert Volume.calculate_property(mask1, image.spacing, 2) == 2**3 * (100 * 30) * (50 * 60) * (50 * 60)

        image = get_square_image()
        mask1 = image.get_channel(0) > 40
        assert Volume.calculate_property(mask1, image.spacing, 2) == 2**2 * (50 * 60) * (50 * 60)

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0) > 80
        assert Volume.calculate_property(mask, image.spacing, 1) == 0


class TestVoxels:
    def test_parameters(self):
        assert Voxels.get_units(3) == symbols("1")
        assert Voxels.get_units(2) == symbols("1")
        assert Voxels.need_channel() is False
        leaf = Voxels.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert Voxels.calculate_property(mask1) == 30 * 60 * 60
        assert Voxels.calculate_property(mask2) == 20 * 40 * 40
        assert Voxels.calculate_property(mask3) == 30 * 60 * 60 - 20 * 40 * 40

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert Voxels.calculate_property(mask1) == 60 * 60
        assert Voxels.calculate_property(mask2) == 40 * 40
        assert Voxels.calculate_property(mask3) == 60**2 - 40**2

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0) > 80
        assert Voxels.calculate_property(mask) == 0


class TestComponentsNumber:
    def test_parameters(self):
        assert ComponentsNumber.get_units(3) == symbols("count")
        assert ComponentsNumber.get_units(2) == symbols("count")
        assert ComponentsNumber.need_channel() is False
        leaf = ComponentsNumber.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        assert ComponentsNumber.calculate_property(mask1) == 1
        assert ComponentsNumber.calculate_property(mask2) == 1
        assert ComponentsNumber.calculate_property(image.get_channel(0)) == 2

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        assert ComponentsNumber.calculate_property(mask1) == 1
        assert ComponentsNumber.calculate_property(mask2) == 1
        assert ComponentsNumber.calculate_property(image.get_channel(0)) == 2

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0) > 80
        assert ComponentsNumber.calculate_property(mask) == 0


class TestMaximumPixelBrightness:
    def test_parameters(self):
        assert MaximumPixelBrightness.get_units(3) == symbols("Pixel_brightness")
        assert MaximumPixelBrightness.get_units(2) == symbols("Pixel_brightness")
        assert MaximumPixelBrightness.need_channel() is True
        leaf = MaximumPixelBrightness.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert MaximumPixelBrightness.calculate_property(mask1, image.get_channel(0)) == 70
        assert MaximumPixelBrightness.calculate_property(mask2, image.get_channel(0)) == 70
        assert MaximumPixelBrightness.calculate_property(mask3, image.get_channel(0)) == 50

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0) > 40
        mask2 = image.get_channel(0) > 60
        mask3 = mask1 * ~mask2
        assert MaximumPixelBrightness.calculate_property(mask1, image.get_channel(0)) == 70
        assert MaximumPixelBrightness.calculate_property(mask2, image.get_channel(0)) == 70
        assert MaximumPixelBrightness.calculate_property(mask3, image.get_channel(0)) == 50

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0) > 80
        assert MaximumPixelBrightness.calculate_property(mask, image.get_channel(0)) == 0


@pytest.mark.parametrize("threshold", [80, 60, 40, 0])
@pytest.mark.parametrize("image", [get_square_image(), get_cube_image()], ids=["square", "cube"])
@pytest.mark.parametrize(
    ("calc_class", "np_method"),
    [
        (MinimumPixelBrightness, np.min),
        (MaximumPixelBrightness, np.max),
        (MedianPixelBrightness, np.median),
        (MeanPixelBrightness, np.mean),
        (StandardDeviationOfPixelBrightness, np.std),
    ],
)
def test_pixel_brightness(image, threshold, calc_class, np_method):
    channel = image.get_channel(0)
    mask = channel > threshold
    assert calc_class.calculate_property(mask, channel) == (np_method(channel[mask]) if np.any(mask) else 0)


@pytest.mark.parametrize(
    "calc_class",
    [MinimumPixelBrightness, MaximumPixelBrightness, MeanPixelBrightness, StandardDeviationOfPixelBrightness],
)
def test_parameters_pixel_brightness(calc_class):
    assert calc_class.get_units(3) == symbols("Pixel_brightness")
    assert calc_class.get_units(2) == symbols("Pixel_brightness")
    assert calc_class.need_channel() is True
    leaf = calc_class.get_starting_leaf()
    assert isinstance(leaf, Leaf)
    assert leaf.area is None
    assert leaf.per_component is None
    assert leaf.channel is None


class TestMoment:
    def test_parameters(self):
        assert Moment.get_units(3) == symbols("{}") ** 2 * symbols("Pixel_brightness")
        assert Moment.get_units(2) == symbols("{}") ** 2 * symbols("Pixel_brightness")
        assert Moment.need_channel() is True
        leaf = Moment.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize("image", [get_cube_image(), get_square_image()], ids=["cube", "square"])
    def test_image(self, image):
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = image.get_channel(0)[0] >= 0
        in1 = Moment.calculate_property(mask1, image.get_channel(0), image.spacing)
        in2 = Moment.calculate_property(mask2, image.get_channel(0), image.spacing)
        in3 = Moment.calculate_property(mask3, image.get_channel(0), image.spacing)
        assert in1 == in3
        assert in1 > in2

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0)[0] > 80
        assert Moment.calculate_property(mask, image.get_channel(0), image.spacing) == 0

    def test_values(self):
        spacing = (10, 6, 6)
        image_array = np.zeros((10, 16, 16))
        mask = np.ones(image_array.shape)
        image_array[5, 8, 8] = 1
        assert Moment.calculate_property(mask, image_array, spacing) == 0
        image_array[5, 8, 9] = 1
        assert Moment.calculate_property(mask, image_array, spacing) == (0.5 * 6) ** 2 * 2
        image_array = np.zeros((10, 16, 16))
        image_array[5, 8, 8] = 1
        image_array[5, 10, 8] = 3
        assert Moment.calculate_property(mask, image_array, spacing) == 9**2 + 3**2 * 3
        image_array = np.zeros((10, 16, 16))
        image_array[5, 6, 8] = 3
        image_array[5, 10, 8] = 3
        assert Moment.calculate_property(mask, image_array, spacing) == 3 * 2 * 12**2

    def test_density_mass_center(self):
        spacing = (10, 6, 6)
        image_array = np.zeros((10, 16, 16))
        image_array[5, 8, 8] = 1
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 48, 48)))
        image_array[5, 9, 8] = 1
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 51, 48)))
        image_array[5, 8:10, 9] = 1
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 51, 51)))
        image_array = np.zeros((10, 16, 16))
        image_array[2, 5, 5] = 1
        image_array[8, 5, 5] = 1
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 30, 30)))
        image_array = np.zeros((10, 16, 16))
        image_array[3:8, 4:13, 4:13] = 1
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 48, 48)))
        image_array = np.zeros((10, 16, 16))
        image_array[5, 8, 8] = 1
        image_array[5, 10, 8] = 3
        assert np.all(np.array(density_mass_center(image_array, spacing)) == np.array((50, 57, 48)))
        assert np.all(np.array(density_mass_center(image_array[5], spacing[1:])) == np.array((57, 48)))
        assert np.all(np.array(density_mass_center(image_array[5:6], spacing)) == np.array((0, 57, 48)))


class TestMainAxis:
    @pytest.mark.parametrize("method", [FirstPrincipalAxisLength, SecondPrincipalAxisLength, ThirdPrincipalAxisLength])
    def test_parameters(self, method):
        assert method.get_units(3) == symbols("{}")
        assert method.get_units(2) == symbols("{}")
        assert method.need_channel() is True
        leaf = method.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize("image", [get_cube_image(), get_square_image()], ids=["cube", "square"])
    @pytest.mark.parametrize(
        ("method", "scalar", "last"),
        [(FirstPrincipalAxisLength, 20, 0), (SecondPrincipalAxisLength, 10, 0), (ThirdPrincipalAxisLength, 10, 1)],
    )
    @pytest.mark.parametrize(("threshold", "len_scalar"), [(40, 59), (60, 39)])
    @pytest.mark.parametrize("result_scalar", [1, 0.5, 3])
    def test_cube(self, image, method, scalar, threshold, len_scalar, last, result_scalar):
        image = image.substitute(image_spacing=(10, 10, 20))
        channel = image.get_channel(0)
        mask = channel[0] > threshold
        len_scalar = len_scalar - last * ((100 - threshold) / 2)
        if image.is_2d and last:
            return
        assert (
            method.calculate_property(
                area_array=mask,
                channel=channel,
                help_dict={},
                voxel_size=image.spacing,
                result_scalar=result_scalar,
                _area=AreaType.Mask,
            )
            == scalar * len_scalar * result_scalar
        )

    def test_empty(self, cube_image):
        mask = cube_image.get_channel(0)[0] > 80
        assert (
            ThirdPrincipalAxisLength.calculate_property(
                area_array=mask,
                channel=cube_image.get_channel(0),
                help_dict={},
                voxel_size=cube_image.spacing,
                result_scalar=1,
                _area=AreaType.ROI,
            )
            == 0
        )

    @pytest.mark.parametrize(
        ("method", "result"),
        [(FirstPrincipalAxisLength, 20 * 59), (SecondPrincipalAxisLength, 10 * 59), (ThirdPrincipalAxisLength, 0)],
    )
    def test_without_help_dict(self, square_image, method, result):
        square_image = square_image.substitute(image_spacing=(10, 10, 20))
        mask1 = square_image.get_channel(0)[0] > 40
        assert (
            method.calculate_property(
                area_array=mask1,
                channel=square_image.get_channel(0),
                voxel_size=square_image.spacing,
                result_scalar=1,
                _area=AreaType.Mask,
            )
            == result
        )


class TestSurface:
    def test_parameters(self):
        assert Surface.get_units(3) == symbols("{}") ** 2
        assert Surface.get_units(2) == symbols("{}") ** 2
        assert Surface.need_channel() is False
        leaf = Surface.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert Surface.calculate_property(mask1, image.spacing, 1) == 6 * (60 * 50) ** 2
        assert Surface.calculate_property(mask2, image.spacing, 1) == 6 * (40 * 50) ** 2
        assert Surface.calculate_property(mask3, image.spacing, 1) == 6 * (60 * 50) ** 2 + 6 * (40 * 50) ** 2

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert Surface.calculate_property(mask1, image.spacing, 1) == 4 * (60 * 50)
        assert Surface.calculate_property(mask2, image.spacing, 1) == 4 * (40 * 50)
        assert Surface.calculate_property(mask3, image.spacing, 1) == 4 * (60 * 50) + 4 * (40 * 50)

    def test_scale(self):
        image = get_cube_image()
        mask1 = image.get_channel(0)[0] > 40
        assert Surface.calculate_property(mask1, image.spacing, 3) == 3**2 * 6 * (60 * 50) ** 2

        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        assert Surface.calculate_property(mask1, image.spacing, 3) == 3 * 4 * (60 * 50)

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0)[0] > 80
        assert Surface.calculate_property(mask, image.spacing, 1) == 0


class TestRimVolume:
    def test_parameters(self):
        assert RimVolume.get_units(3) == symbols("{}") ** 3
        assert RimVolume.get_units(2) == symbols("{}") ** 2
        assert RimVolume.need_channel() is False
        leaf = RimVolume.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is AreaType.Mask
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize("image", [get_cube_image(), get_square_image()], ids=["cube", "square"])
    @pytest.mark.parametrize("scale", [1, 4])
    def test_image(self, image, scale):
        image = image.substitute(image_spacing=tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))

        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        result_scale = reduce(lambda x, y: x * y, image.voxel_size)
        exp = 2 if image.is_2d else 3
        assert (
            RimVolume.calculate_property(
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=scale,
                distance=10 * 50,
                units=Units.nm,
            )
            == np.count_nonzero(mask3) * result_scale * scale**exp
        )
        assert (
            RimVolume.calculate_property(
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=scale,
                distance=10 * 50,
                units=Units.nm,
            )
            == 0
        )

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0)[0] > 80
        mask1 = image.get_channel(0)[0] > 40
        assert (
            RimVolume.calculate_property(
                area_array=mask1,
                mask=mask,
                voxel_size=image.voxel_size,
                result_scalar=UNIT_SCALE[Units.nm.value],
                distance=10 * 50,
                units=Units.nm,
            )
            == 0
        )
        assert (
            RimVolume.calculate_property(
                area_array=mask,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=UNIT_SCALE[Units.nm.value],
                distance=10 * 50,
                units=Units.nm,
            )
            == 0
        )
        assert (
            RimVolume.calculate_property(
                area_array=mask,
                mask=mask,
                voxel_size=image.voxel_size,
                result_scalar=UNIT_SCALE[Units.nm.value],
                distance=10 * 50,
                units=Units.nm,
            )
            == 0
        )


class TestRimPixelBrightnessSum:
    def test_parameters(self):
        assert RimPixelBrightnessSum.get_units(3) == symbols("Pixel_brightness")
        assert RimPixelBrightnessSum.get_units(2) == symbols("Pixel_brightness")
        assert RimPixelBrightnessSum.need_channel() is True
        leaf = RimPixelBrightnessSum.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is AreaType.Mask
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize("image", [get_cube_image(), get_square_image()], ids=["cube", "square"])
    def test_image(self, image):
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        assert (
            RimPixelBrightnessSum.calculate_property(
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                distance=10 * 50,
                units=Units.nm,
                channel=image.get_channel(0),
            )
            == np.count_nonzero(mask3) * 50
        )
        assert (
            RimPixelBrightnessSum.calculate_property(
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                distance=10 * 50,
                units=Units.nm,
                channel=image.get_channel(0),
            )
            == 0
        )

    def test_empty(self):
        image = get_cube_image()
        mask = image.get_channel(0)[0] > 80
        mask1 = image.get_channel(0)[0] > 40
        assert (
            RimPixelBrightnessSum.calculate_property(
                area_array=mask1,
                mask=mask,
                voxel_size=image.voxel_size,
                distance=10 * 50,
                channel=image.get_channel(0),
                units=Units.nm,
            )
            == 0
        )
        assert (
            RimPixelBrightnessSum.calculate_property(
                area_array=mask,
                mask=mask1,
                voxel_size=image.voxel_size,
                distance=10 * 50,
                channel=image.get_channel(0),
                units=Units.nm,
            )
            == 0
        )
        assert (
            RimPixelBrightnessSum.calculate_property(
                area_array=mask,
                mask=mask,
                voxel_size=image.voxel_size,
                distance=10 * 50,
                channel=image.get_channel(0),
                units=Units.nm,
            )
            == 0
        )


class TestSphericity:
    def test_parameters(self):
        assert Sphericity.get_units(3) == 1
        assert Sphericity.get_units(2) == 1
        assert Sphericity.need_channel() is False
        leaf = Sphericity.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is None
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube(self):
        image = get_cube_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        mask1_radius = np.sqrt(2 * (50 * 59) ** 2 + (100 * 29) ** 2) / 2
        mask1_volume = np.count_nonzero(mask1) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask1, voxel_size=image.voxel_size, result_scalar=1),
            mask1_volume / (4 / 3 * pi * mask1_radius**3),
        )

        mask2_radius = np.sqrt(2 * (50 * 39) ** 2 + (100 * 19) ** 2) / 2
        mask2_volume = np.count_nonzero(mask2) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask2, voxel_size=image.voxel_size, result_scalar=1),
            mask2_volume / (4 / 3 * pi * mask2_radius**3),
        )

        mask3_radius = mask1_radius
        mask3_volume = np.count_nonzero(mask3) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask3, voxel_size=image.voxel_size, result_scalar=1),
            mask3_volume / (4 / 3 * pi * mask3_radius**3),
        )

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        mask3 = mask1 * ~mask2
        mask1_radius = np.sqrt(2 * (50 * 59) ** 2) / 2
        mask1_volume = np.count_nonzero(mask1) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask1, voxel_size=image.voxel_size, result_scalar=1),
            mask1_volume / (pi * mask1_radius**2),
        )

        mask2_radius = np.sqrt(2 * (50 * 39) ** 2) / 2
        mask2_volume = np.count_nonzero(mask2) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask2, voxel_size=image.voxel_size, result_scalar=1),
            mask2_volume / (pi * mask2_radius**2),
        )

        mask3_radius = mask1_radius
        mask3_volume = np.count_nonzero(mask3) * reduce(lambda x, y: x * y, image.voxel_size)
        assert isclose(
            Sphericity.calculate_property(area_array=mask3, voxel_size=image.voxel_size, result_scalar=1),
            mask3_volume / (pi * mask3_radius**2),
        )


@pytest.fixture
def two_comp_img():
    data = np.zeros((30, 30, 60), dtype=np.uint16)
    data[5:-5, 5:-5, 5:29] = 60
    data[5:-5, 5:-5, 31:-5] = 50
    return Image(data, spacing=(100, 100, 50), file_path="", axes_order="ZYX")


class TestDistanceMaskSegmentation:
    def test_parameters(self):
        assert DistanceMaskROI.get_units(3) == symbols("{}")
        assert DistanceMaskROI.get_units(2) == symbols("{}")
        assert DistanceMaskROI.need_channel() is True
        leaf = DistanceMaskROI.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is AreaType.Mask
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize(
        ("d_mask", "d_seg"), itertools.product([DistancePoint.Geometrical_center, DistancePoint.Mass_center], repeat=2)
    )
    def test_cube_zero(self, cube_image, d_mask, d_seg):
        mask1 = cube_image.get_channel(0)[0] > 40
        mask2 = cube_image.get_channel(0)[0] > 60
        assert (
            DistanceMaskROI.calculate_property(
                channel=cube_image.get_channel(0),
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
                distance_from_mask=d_mask,
                distance_to_roi=d_seg,
            )
            == 0
        )

    @pytest.mark.parametrize(
        ("d_mask", "d_seg", "dist"),
        [
            (DistancePoint.Border, DistancePoint.Geometrical_center, 1400),
            (DistancePoint.Geometrical_center, DistancePoint.Border, 900),
            (DistancePoint.Border, DistancePoint.Border, 500),
        ],
    )
    def test_cube(self, cube_image, d_mask, d_seg, dist):
        mask1 = cube_image.get_channel(0)[0] > 40
        mask2 = cube_image.get_channel(0)[0] > 60

        assert (
            DistanceMaskROI.calculate_property(
                channel=cube_image.get_channel(0),
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
                distance_from_mask=d_mask,
                distance_to_roi=d_seg,
            )
            == dist
        )

    @pytest.mark.parametrize(
        ("comp1", "comp2"), itertools.product([DistancePoint.Geometrical_center, DistancePoint.Mass_center], repeat=2)
    )
    @pytest.mark.parametrize(
        "area_gen", [partial(eq, 50), partial(eq, 60), partial(lt, 0)], ids=["eq50", "eq60", "all"]
    )
    def test_two_components_center(self, comp1, comp2, two_comp_img, area_gen):
        channel = two_comp_img.get_channel(0)
        mask = np.zeros(two_comp_img.shape[1:], dtype=np.uint8)
        mask[2:-2, 2:-2, 2:-2] = 1
        area_array = area_gen(two_comp_img.get_channel(0)[0])
        if comp1 == DistancePoint.Geometrical_center:
            mask_mid = np.mean(np.nonzero(mask), axis=1)
        else:
            mask_mid = np.average(np.nonzero(mask), axis=1, weights=channel[0][mask > 0])
        if comp2 == DistancePoint.Geometrical_center:
            area_mid = np.mean(np.nonzero(area_array), axis=1)
        else:
            area_mid = np.average(np.nonzero(area_array), axis=1, weights=channel[0][area_array])
        assert isclose(
            DistanceMaskROI.calculate_property(
                channel=channel,
                area_array=area_array,
                mask=mask,
                voxel_size=two_comp_img.voxel_size,
                result_scalar=1,
                distance_from_mask=comp1,
                distance_to_roi=comp2,
            ),
            np.sqrt(np.sum(((mask_mid - area_mid) * (100, 50, 50)) ** 2)),
        )

    def test_two_components_border(self, two_comp_img):
        mask = np.zeros(two_comp_img.shape[1:], dtype=np.uint8)
        mask[2:-2, 2:-2, 2:-2] = 1

        assert (
            DistanceMaskROI.calculate_property(
                two_comp_img.get_channel(0),
                two_comp_img.get_channel(0)[0],
                mask,
                two_comp_img.voxel_size,
                1,
                DistancePoint.Border,
                DistancePoint.Geometrical_center,
            )
            == 1200
        )

        assert (
            DistanceMaskROI.calculate_property(
                two_comp_img.get_channel(0),
                two_comp_img.get_channel(0)[0],
                mask,
                two_comp_img.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Border,
            )
            == 50
        )

        assert (
            DistanceMaskROI.calculate_property(
                two_comp_img.get_channel(0),
                two_comp_img.get_channel(0)[0],
                mask,
                two_comp_img.voxel_size,
                1,
                DistancePoint.Border,
                DistancePoint.Border,
            )
            == 150
        )

        assert (
            DistanceMaskROI.calculate_property(
                two_comp_img.get_channel(0),
                two_comp_img.get_channel(0)[0] == 50,
                mask,
                two_comp_img.voxel_size,
                1,
                DistancePoint.Border,
                DistancePoint.Border,
            )
            == 150
        )

        assert (
            DistanceMaskROI.calculate_property(
                two_comp_img.get_channel(0),
                two_comp_img.get_channel(0)[0] == 60,
                mask,
                two_comp_img.voxel_size,
                1,
                DistancePoint.Border,
                DistancePoint.Border,
            )
            == 150
        )

    def test_square(self):
        image = get_square_image()
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        assert (
            DistanceMaskROI.calculate_property(
                image.get_channel(0),
                mask2,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Geometrical_center,
            )
            == 0
        )
        mask3 = mask2.astype(np.uint8)
        mask3[:, 50:] = 2
        mask3[mask2 == 0] = 0

        assert (
            DistanceMaskROI.calculate_property(
                image.get_channel(0),
                mask2,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Geometrical_center,
            )
            == 0
        )

        assert (
            DistanceMaskROI.calculate_property(
                mask3,
                mask3 == 1,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Geometrical_center,
            )
            == 500
        )

        assert (
            DistanceMaskROI.calculate_property(
                mask3,
                mask3 == 2,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Geometrical_center,
            )
            == 500
        )

        assert (
            DistanceMaskROI.calculate_property(
                mask3,
                mask3 == 1,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Mass_center,
            )
            == 500
        )

        assert (
            DistanceMaskROI.calculate_property(
                mask3,
                mask3 == 2,
                mask1,
                image.voxel_size,
                1,
                DistancePoint.Geometrical_center,
                DistancePoint.Mass_center,
            )
            == 500
        )

        assert isclose(
            DistanceMaskROI.calculate_property(
                mask3, mask2, mask1, image.voxel_size, 1, DistancePoint.Geometrical_center, DistancePoint.Mass_center
            ),
            1000 * 2 / 3 - 500,
        )


class TestSplitOnPartVolume:
    def test_parameters(self):
        assert SplitOnPartVolume.get_units(3) == symbols("{}") ** 3
        assert SplitOnPartVolume.get_units(2) == symbols("{}") ** 2
        assert SplitOnPartVolume.need_channel() is False
        leaf = SplitOnPartVolume.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is AreaType.Mask
        assert leaf.per_component is None
        assert leaf.channel is None

    def test_cube_equal_radius(self, cube_image):
        cube_image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in cube_image.spacing))

        mask1 = cube_image.get_channel(0)[0] > 40
        mask2 = cube_image.get_channel(0)[0] > 60
        result_scale = reduce(lambda x, y: x * y, cube_image.voxel_size)

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == (30 * 60 * 60 - 20 * 40 * 40) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=2,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == (20 * 40 * 40 - 10 * 20 * 20) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=3,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == (10 * 20 * 20) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=4,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=2,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == (20 * 40 * 40 - 10 * 20 * 20) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=3,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == (10 * 20 * 20) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=4,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

    def test_result_scalar(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        result_scale = reduce(lambda x, y: x * y, image.voxel_size)

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=3,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=2,
            )
            == (10 * 20 * 20) * result_scale * 8
        )

    @pytest.mark.parametrize(
        ("nr", "volume", "diff_array"),
        [
            (1, (40 * 60 * 60 - 36 * 52 * 52), False),
            (2, (36 * 52 * 52 - 30 * 40 * 40), False),
            (3, (30 * 40 * 40), False),
            (4, 0, False),
            (1, 0, True),
            (2, 0, True),
            (3, (30 * 40 * 40), True),
            (4, 0, True),
        ],
    )
    def test_cube_equal_volume_simple(self, nr, volume, diff_array):
        data = np.zeros((60, 100, 100), dtype=np.uint16)
        data[10:50, 20:80, 20:80] = 50
        data[15:45, 30:70, 30:70] = 70
        image = Image(data, spacing=(2, 1, 1), file_path="", axes_order="ZYX")
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60
        result_scale = reduce(lambda x, y: x * y, image.voxel_size)

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=nr,
                num_of_parts=3,
                equal_volume=True,
                area_array=mask2 if diff_array else mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == volume * result_scale
        )

    def test_square_equal_radius(self):
        image = get_square_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60

        result_scale = reduce(lambda x, y: x * y, image.voxel_size)

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (60**2 - 40**2) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=2,
                equal_volume=False,
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (60 * 60 - 30**2) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=2,
                equal_volume=False,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (40 * 40 - 30 * 30) * result_scale
        )

    def test_square_equal_volume(self):
        image = get_square_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60

        result_scale = reduce(lambda x, y: x * y, image.voxel_size)

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=True,
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (60 * 60 - 50 * 50) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=2,
                equal_volume=True,
                area_array=mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (60**2 - 44 * 44) * result_scale
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=3,
                equal_volume=True,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=1,
                num_of_parts=2,
                equal_volume=True,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == 0
        )

        assert (
            SplitOnPartVolume.calculate_property(
                part_selection=2,
                num_of_parts=2,
                equal_volume=True,
                area_array=mask2,
                mask=mask1,
                voxel_size=image.voxel_size,
                result_scalar=1,
            )
            == (40 * 40) * result_scale
        )


class TestSplitOnPartPixelBrightnessSum:
    def test_parameters(self):
        assert SplitOnPartPixelBrightnessSum.get_units(3) == symbols("Pixel_brightness")
        assert SplitOnPartPixelBrightnessSum.get_units(2) == symbols("Pixel_brightness")
        assert SplitOnPartPixelBrightnessSum.need_channel() is True
        leaf = SplitOnPartPixelBrightnessSum.get_starting_leaf()
        assert isinstance(leaf, Leaf)
        assert leaf.area is AreaType.Mask
        assert leaf.per_component is None
        assert leaf.channel is None

    @pytest.mark.parametrize(
        ("nr", "sum_val", "diff_array"),
        [
            (1, (30 * 60 * 60 - 20 * 40 * 40) * 50, False),
            (2, (20 * 40 * 40 - 10 * 20 * 20) * 70, False),
            (3, (10 * 20 * 20) * 70, False),
            (4, 0, False),
            (1, 0, True),
            (2, (20 * 40 * 40 - 10 * 20 * 20) * 70, True),
            (3, (10 * 20 * 20) * 70, True),
            (4, 0, True),
        ],
    )
    def test_cube_equal_radius(self, cube_image, nr, sum_val, diff_array):
        cube_image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in cube_image.spacing))

        mask1 = cube_image.get_channel(0)[0] > 40
        mask2 = cube_image.get_channel(0)[0] > 60

        assert (
            SplitOnPartPixelBrightnessSum.calculate_property(
                part_selection=nr,
                num_of_parts=3,
                equal_volume=False,
                area_array=mask2 if diff_array else mask1,
                mask=mask1,
                voxel_size=cube_image.voxel_size,
                channel=cube_image.get_channel(0),
            )
            == sum_val
        )

    @pytest.mark.parametrize(
        ("nr", "sum_val", "diff_array"),
        [
            (1, (40 * 60 * 60 - 36 * 52 * 52) * 50, False),
            (2, (36 * 52 * 52 - 30 * 40 * 40) * 50, False),
            (3, (30 * 40 * 40) * 70, False),
            (4, 0, False),
            (1, 0, True),
            (2, 0, True),
            (3, (30 * 40 * 40) * 70, True),
            (4, 0, True),
        ],
    )
    def test_cube_equal_volume(self, nr, sum_val, diff_array):
        data = np.zeros((1, 60, 100, 100), dtype=np.uint16)
        data[0, 10:50, 20:80, 20:80] = 50
        data[0, 15:45, 30:70, 30:70] = 70
        image = Image(data, spacing=(100, 50, 50), file_path="", axes_order="TZYX")
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60

        assert (
            SplitOnPartPixelBrightnessSum.calculate_property(
                part_selection=nr,
                num_of_parts=3,
                equal_volume=True,
                area_array=mask2 if diff_array else mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                channel=image.get_channel(0),
            )
            == sum_val
        )

    @pytest.mark.parametrize(
        ("nr", "sum_val", "diff_array", "equal_volume"),
        [
            (3, (60 * 60 - 40 * 40) * 50, False, False),
            (2, (60**2 - 40 * 40) * 50 + (40 * 40 - 30 * 30) * 70, False, False),
            (3, 0, True, False),
            (2, (40**2 - 30**2) * 70, True, False),
            (3, (60 * 60 - 50**2) * 50, False, True),
            (2, (60 * 60 - 44 * 44) * 50, False, True),
            (3, 0, True, True),
            (2, 0, True, True),
        ],
    )
    def test_square(self, nr, sum_val, diff_array, equal_volume):
        image = get_square_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        mask1 = image.get_channel(0)[0] > 40
        mask2 = image.get_channel(0)[0] > 60

        assert (
            SplitOnPartPixelBrightnessSum.calculate_property(
                part_selection=1,
                num_of_parts=nr,
                equal_volume=equal_volume,
                area_array=mask2 if diff_array else mask1,
                mask=mask1,
                voxel_size=image.voxel_size,
                channel=image.get_channel(0),
            )
            == sum_val
        )


class TestStatisticProfile:
    def test_cube_volume_area_type(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Mask without segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        tot_vol, seg_vol, rim_vol = list(result.values())
        assert isclose(tot_vol[0], seg_vol[0] + rim_vol[0])
        assert result.get_units()[0] == "μm**3"

    def test_square_volume_area_type(self):
        image = get_square_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Mask without segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        tot_vol, seg_vol, rim_vol = list(result.values())
        assert isclose(tot_vol[0], seg_vol[0] + rim_vol[0])
        assert result.get_units()[0] == "μm**2"

    def test_cube_pixel_sum_area_type(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.Mask, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Segmentation PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Mask without segmentation PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        tot_vol, seg_vol, rim_vol = list(result.values())
        assert isclose(tot_vol[0], seg_vol[0] + rim_vol[0])

    def test_cube_surface_area_type(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask Surface",
                calculation_tree=Surface.get_starting_leaf().replace_(
                    area=AreaType.Mask, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Segmentation Surface",
                calculation_tree=Surface.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Mask without segmentation Surface",
                calculation_tree=Surface.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        tot_vol, seg_vol, rim_vol = list(result.values())
        assert isclose(tot_vol[0] + seg_vol[0], rim_vol[0])

    def test_cube_density(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Mask without segmentation Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Mask PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.Mask, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Segmentation PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Mask without segmentation PixelBrightnessSum",
                calculation_tree=PixelBrightnessSum.get_starting_leaf().replace_(
                    area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Mask Volume/PixelBrightnessSum",
                calculation_tree=Node(
                    left=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
                    op="/",
                    right=PixelBrightnessSum.get_starting_leaf().replace_(
                        area=AreaType.Mask, per_component=PerComponent.No
                    ),
                ),
            ),
            MeasurementEntry(
                name="Segmentation Volume/PixelBrightnessSum",
                calculation_tree=Node(
                    left=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
                    op="/",
                    right=PixelBrightnessSum.get_starting_leaf().replace_(
                        area=AreaType.ROI, per_component=PerComponent.No
                    ),
                ),
            ),
            MeasurementEntry(
                name="Mask without segmentation Volume/PixelBrightnessSum",
                calculation_tree=Node(
                    left=Volume.get_starting_leaf().replace_(
                        area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                    ),
                    op="/",
                    right=PixelBrightnessSum.get_starting_leaf().replace_(
                        area=AreaType.Mask_without_ROI, per_component=PerComponent.No
                    ),
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        values = list(result.values())
        for i in range(3):
            volume, brightness, density = values[i::3]
            assert isclose(volume[0] / brightness[0], density[0])

    def test_cube_volume_power(self):
        image = get_cube_image()
        image.set_spacing(tuple(x / UNIT_SCALE[Units.nm.value] for x in image.spacing))
        image.set_mask((image.get_channel(0)[0] > 40).astype(np.uint8))
        segmentation = (image.get_channel(0)[0] > 60).astype(np.uint8)

        statistics = [
            MeasurementEntry(
                name="Mask Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Mask Volume power 2",
                calculation_tree=Volume.get_starting_leaf().replace_(
                    area=AreaType.Mask, per_component=PerComponent.No, power=2
                ),
            ),
            MeasurementEntry(
                name="Mask Volume 2",
                calculation_tree=Node(
                    left=Volume.get_starting_leaf().replace_(
                        area=AreaType.Mask, per_component=PerComponent.No, power=2
                    ),
                    op="/",
                    right=Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.No),
                ),
            ),
            MeasurementEntry(
                name="Mask Volume power -1",
                calculation_tree=Volume.get_starting_leaf().replace_(
                    area=AreaType.Mask, per_component=PerComponent.No, power=-1
                ),
            ),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.µm,
        )
        vol1, vol2, vol3, vol4 = list(result.values())
        assert isclose(vol1[0], vol3[0])
        assert isclose(vol1[0] ** 2, vol2[0])
        assert isclose(vol1[0] * vol4[0], 1)

    def test_per_component_cache_collision(self):
        image = get_two_components_image()
        image.set_mask(get_two_component_mask())
        segmentation = np.zeros(image.mask.shape, dtype=np.uint8)
        segmentation[image.get_channel(0) == 50] = 1
        segmentation[image.get_channel(0) == 60] = 2
        statistics = [
            MeasurementEntry(
                name="Volume",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Volume per component",
                calculation_tree=Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.Yes),
            ),
            MeasurementEntry(
                name="Diameter",
                calculation_tree=Diameter.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Diameter per component",
                calculation_tree=Diameter.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.Yes
                ),
            ),
            MeasurementEntry(
                name="MaximumPixelBrightness",
                calculation_tree=MaximumPixelBrightness.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="MaximumPixelBrightness per component",
                calculation_tree=MaximumPixelBrightness.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.Yes
                ),
            ),
            MeasurementEntry(
                name="Sphericity",
                calculation_tree=Sphericity.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="Sphericity per component",
                calculation_tree=Sphericity.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.Yes
                ),
            ),
            MeasurementEntry(
                name="LongestMainAxisLength",
                calculation_tree=FirstPrincipalAxisLength.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.No
                ),
            ),
            MeasurementEntry(
                name="LongestMainAxisLength per component",
                calculation_tree=FirstPrincipalAxisLength.get_starting_leaf().replace_(
                    area=AreaType.ROI, per_component=PerComponent.Yes
                ),
            ),
        ]

        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.nm,
        )
        assert result["Volume"][0] == result["Volume per component"][0][0] + result["Volume per component"][0][1]
        assert len(result["Diameter per component"][0]) == 2
        assert result["MaximumPixelBrightness"][0] == 60
        assert result["MaximumPixelBrightness per component"][0] == [50, 60]
        assert result["Sphericity per component"][0] == [
            Sphericity.calculate_property(
                area_array=segmentation[0] == 1, voxel_size=image.voxel_size, result_scalar=UNIT_SCALE[Units.nm.value]
            ),
            Sphericity.calculate_property(
                area_array=segmentation[0] == 2, voxel_size=image.voxel_size, result_scalar=UNIT_SCALE[Units.nm.value]
            ),
        ]
        assert np.isclose(result["LongestMainAxisLength"][0], 55 * 50 * UNIT_SCALE[Units.nm.value])
        assert np.isclose(result["LongestMainAxisLength per component"][0][0], 35 * 50 * UNIT_SCALE[Units.nm.value])
        assert np.isclose(result["LongestMainAxisLength per component"][0][1], 26 * 50 * UNIT_SCALE[Units.nm.value])

    def test_all_variants(self, bundle_test_dir):
        """This test check if all calculations finished, not values."""
        file_path = os.path.join(bundle_test_dir, "measurements_profile.json")
        assert os.path.exists(file_path)
        profile = load_metadata(file_path)["all_statistic"]
        image = get_two_components_image()
        image.set_mask(get_two_component_mask())
        segmentation = np.zeros(image.mask.shape, dtype=np.uint8)
        segmentation[image.get_channel(0) == 50] = 1
        segmentation[image.get_channel(0) == 60] = 2
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.nm,
        )
        names = {x.name for x in profile.chosen_fields}
        assert names == set(result.keys())

    def test_proportion(self):
        image = get_two_components_image()
        image.set_mask(get_two_component_mask())
        segmentation = np.zeros(image.mask.shape, dtype=np.uint8)
        segmentation[image.get_channel(0) == 50] = 1
        segmentation[image.get_channel(0) == 60] = 2
        leaf1 = Volume.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.Yes)
        leaf2 = Volume.get_starting_leaf().replace_(area=AreaType.Mask, per_component=PerComponent.Yes)
        leaf3 = Volume.get_starting_leaf().replace_(area=AreaType.Mask_without_ROI, per_component=PerComponent.Yes)
        leaf4 = PixelBrightnessSum.get_starting_leaf().replace_(area=AreaType.ROI, per_component=PerComponent.Yes)
        statistics = [
            MeasurementEntry(
                name="ROI Volume per component",
                calculation_tree=leaf1,
            ),
            MeasurementEntry(
                name="Mask Volume per component",
                calculation_tree=leaf2,
            ),
            MeasurementEntry(
                name="ROI Volume per component/Mask Volume per component",
                calculation_tree=Node(left=leaf1, op="/", right=leaf2),
            ),
            MeasurementEntry(
                name="Mask Volume per component/ROI Volume per component",
                calculation_tree=Node(left=leaf2, op="/", right=leaf1),
            ),
            MeasurementEntry(
                name="Mask Volume per component/Mask without ROI Volume per component",
                calculation_tree=Node(left=leaf2, op="/", right=leaf3),
            ),
            MeasurementEntry(name="Density per component", calculation_tree=Node(left=leaf4, op="/", right=leaf1)),
        ]
        profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
        result = profile.calculate(
            image,
            0,
            segmentation,
            result_units=Units.nm,
        )
        # TODO check values
        assert len(result["ROI Volume per component/Mask Volume per component"][0]) == 2
        assert len(result["Mask Volume per component/ROI Volume per component"][0]) == 2
        assert len(result["Mask Volume per component/Mask without ROI Volume per component"][0]) == 1
        assert len(result["Density per component"][0]) == 2
        assert np.all(
            np.isclose(
                result["Mask Volume per component/ROI Volume per component"][0],
                1 / np.array(result["ROI Volume per component/Mask Volume per component"][0]),
            )
        )


# noinspection DuplicatedCode
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ((AreaType.Mask, PerComponent.No), (AreaType.ROI, PerComponent.Yes), (PerComponent.Yes, AreaType.ROI)),
        ((AreaType.ROI, PerComponent.Yes), (AreaType.Mask, PerComponent.No), (PerComponent.Yes, AreaType.ROI)),
        ((AreaType.Mask, PerComponent.No), (AreaType.ROI, PerComponent.No), (PerComponent.No, AreaType.ROI)),
        ((AreaType.ROI, PerComponent.No), (AreaType.ROI, PerComponent.Yes), (PerComponent.Yes, AreaType.ROI)),
        (
            (AreaType.Mask, PerComponent.No),
            (AreaType.Mask_without_ROI, PerComponent.No),
            (PerComponent.No, AreaType.Mask_without_ROI),
        ),
        ((AreaType.Mask, PerComponent.Yes), (AreaType.ROI, PerComponent.No), (PerComponent.Yes, AreaType.Mask)),
        ((AreaType.ROI, PerComponent.No), (AreaType.Mask, PerComponent.Yes), (PerComponent.Yes, AreaType.Mask)),
        ((AreaType.Mask, PerComponent.Yes), (AreaType.ROI, PerComponent.Yes), (PerComponent.Yes, AreaType.ROI)),
        (
            (AreaType.Mask, PerComponent.No),
            (AreaType.ROI, PerComponent.Per_Mask_component),
            (PerComponent.Per_Mask_component, AreaType.Mask),
        ),
        (
            (AreaType.ROI, PerComponent.Per_Mask_component),
            (AreaType.Mask, PerComponent.Yes),
            (PerComponent.Yes, AreaType.Mask),
        ),
    ],
)
def test_node_component_and_area_info(left, right, expected):
    left_leaf, right_leaf = (
        Leaf(name="Volume", area=area, per_component=per_component) for area, per_component in (left, right)
    )
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[
            MeasurementEntry(name="ratio", calculation_tree=Node(left=left_leaf, op="/", right=right_leaf)),
        ],
    )
    assert profile.get_component_and_area_info() == [expected]


def test_ratio_with_per_component_denominator():
    image = get_two_components_image()
    mask = get_two_component_mask()
    image.set_mask(mask, axes="ZYX")
    roi = np.zeros(mask.shape, dtype=np.uint8)
    roi[image.get_channel(0)[0] == 50] = 1
    roi[image.get_channel(0)[0] == 60] = 2
    mask_leaf = Leaf(name="Volume", area=AreaType.Mask, per_component=PerComponent.No)
    roi_leaf = Leaf(name="Volume", area=AreaType.ROI, per_component=PerComponent.Yes)
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[
            MeasurementEntry(name="ratio", calculation_tree=Node(left=mask_leaf, op="/", right=roi_leaf)),
        ],
    )
    result = profile.calculate(image, 0, roi, Units.nm)
    assert result.get_component_info() == (False, True)
    df = result.to_dataframe()
    assert list(df.index) == [1, 2]
    expected = [np.count_nonzero(mask) / np.count_nonzero(roi == i) for i in (1, 2)]
    npt.assert_allclose(df.iloc[:, 0].to_numpy(dtype=float), expected)


MASK_VOLUME = Leaf(name="Volume", area=AreaType.Mask, per_component=PerComponent.No)
MASK_VOLUME_PER_COMPONENT = Leaf(name="Volume", area=AreaType.Mask, per_component=PerComponent.Yes)
ROI_VOLUME = Leaf(name="Volume", area=AreaType.ROI, per_component=PerComponent.No)
ROI_VOLUME_PER_COMPONENT = Leaf(name="Volume", area=AreaType.ROI, per_component=PerComponent.Yes)
ROI_VOLUME_PER_MASK = Leaf(name="Volume", area=AreaType.ROI, per_component=PerComponent.Per_Mask_component)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (MASK_VOLUME, MASK_VOLUME_PER_COMPONENT, [500 / 200, 500 / 300]),
        (MASK_VOLUME_PER_COMPONENT, ROI_VOLUME, [200 / 60, 300 / 60]),
        (ROI_VOLUME, MASK_VOLUME_PER_COMPONENT, [60 / 200, 60 / 300]),
        (ROI_VOLUME_PER_MASK, MASK_VOLUME_PER_COMPONENT, [30 / 200, 30 / 300]),
        (MASK_VOLUME, ROI_VOLUME_PER_MASK, [500 / 30, 500 / 30]),
        # single value divided by value per component, used as operand of the next division
        (Node(left=ROI_VOLUME, op="/", right=MASK_VOLUME_PER_COMPONENT), ROI_VOLUME_PER_COMPONENT, None),
    ],
)
def test_ratio_mask_components(left, right, expected):
    """Number of ROI components differs from number of mask components."""
    mask = np.zeros((1, 10, 50), dtype=np.uint8)
    mask[:, :, :20] = 1
    mask[:, :, 20:] = 2
    roi = np.zeros(mask.shape, dtype=np.uint8)
    roi[0, 0, :10] = 1
    roi[0, 5, :20] = 2
    roi[0, 0, 20:50] = 3
    image = Image(roi, spacing=(10**-9,) * 3, axes_order="ZYX", mask=mask)
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[MeasurementEntry(name="ratio", calculation_tree=Node(left=left, op="/", right=right))],
    )
    result = profile.calculate(image, 0, roi, Units.nm)
    df = result.to_dataframe()
    if expected is None:
        # ROI components 1 and 2 are in mask component 1, ROI component 3 is in mask component 2
        assert result.get_component_info() == (False, True)
        assert list(df.index) == [1, 2, 3]
        npt.assert_allclose(df.iloc[:, -1], [60 / 200 / 10, 60 / 200 / 20, 60 / 300 / 30])
        return
    assert result.get_component_info() == (True, False)
    assert list(df.index) == [1, 2]
    assert list(df["Mask component"]) == [1, 2]
    npt.assert_allclose(df.iloc[:, -1], expected)
    npt.assert_allclose([row[-1] for row in result.get_separated()], expected)


ROI_TO_MASK_WITHOUT_ROI = Node(
    left=ROI_VOLUME_PER_COMPONENT,
    op="/",
    right=Leaf(name="Volume", area=AreaType.Mask_without_ROI, per_component=PerComponent.Yes),
)


@pytest.mark.parametrize(
    "tree", [ROI_TO_MASK_WITHOUT_ROI, Node(left=MASK_VOLUME, op="/", right=ROI_TO_MASK_WITHOUT_ROI)]
)
def test_prohibited_division_message_in_each_component_row(tree):
    mask = np.ones((1, 10, 20), dtype=np.uint8)
    roi = np.zeros(mask.shape, dtype=np.uint8)
    # more components than letters in message
    for i in range(30):
        roi[0, 2 * (i // 10), 2 * (i % 10)] = i + 1
    image = Image(roi, spacing=(10**-9,) * 3, axes_order="ZYX", mask=mask)
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[
            MeasurementEntry(name="ratio", calculation_tree=tree),
            MeasurementEntry(name="volume", calculation_tree=ROI_VOLUME_PER_COMPONENT),
        ],
    )
    result = profile.calculate(image, 0, roi, Units.nm)
    assert result.get_component_info() == (False, True)
    assert result.get_separated() == [[i, "This division is prohibited", 1] for i in range(1, 31)]
    df = result.to_dataframe()
    assert list(df.index) == list(range(1, 31))
    assert set(df["ratio"]) == {"This division is prohibited"}


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (ROI_VOLUME_PER_COMPONENT, MASK_VOLUME_PER_COMPONENT, [10 / 200, 20 / 300]),
        (MASK_VOLUME_PER_COMPONENT, ROI_VOLUME_PER_COMPONENT, [200 / 10, 300 / 20]),
        (
            Node(left=ROI_VOLUME, op="/", right=MASK_VOLUME_PER_COMPONENT),
            ROI_VOLUME_PER_COMPONENT,
            [30 / 200 / 10, 30 / 300 / 20],
        ),
    ],
)
def test_ratio_mask_labels_not_starting_from_one(left, right, expected):
    """Mask component 1 exists only in the first time frame, so the second one contains labels 2 and 3."""
    mask = np.zeros((2, 1, 10, 50), dtype=np.uint8)
    mask[0] = 1
    mask[1, :, :, :20] = 2
    mask[1, :, :, 20:] = 3
    roi = np.zeros(mask.shape, dtype=np.uint8)
    roi[1, 0, 0, :10] = 1
    roi[1, 0, 0, 20:40] = 2
    image = Image(roi, spacing=(10**-9,) * 3, axes_order="TZYX", mask=mask)
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[MeasurementEntry(name="ratio", calculation_tree=Node(left=left, op="/", right=right))],
    )
    result = profile.calculate(image, 0, roi, Units.nm, time=1)
    assert list(result.components_info.mask_components) == [2, 3]
    assert result.get_component_info() == (False, True)
    npt.assert_allclose([row[-1] for row in result.get_separated()], expected)


class TestMeasurementResult:
    def test_simple(self):
        info = ComponentsInfo(np.arange(0), np.arange(0), {})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = 5, "np", (PerComponent.No, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), (5, "np")]
        assert storage.get_separated() == [[1, 5]]
        assert storage.get_labels() == ["aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), (5, "np")]
        assert storage.get_separated() == [["test.tif", 1, 5]]
        assert storage.get_labels() == ["File name", "aa", "bb"]
        del storage["aa"]
        assert list(storage.keys()) == ["File name", "bb"]

    def test_simple2(self):
        info = ComponentsInfo(np.arange(1, 5), np.arange(1, 5), {i: [i] for i in range(1, 5)})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = 5, "np", (PerComponent.No, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), (5, "np")]
        assert storage.get_separated() == [[1, 5]]
        assert storage.get_labels() == ["aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), (5, "np")]
        assert storage.get_separated() == [["test.tif", 1, 5]]
        assert storage.get_labels() == ["File name", "aa", "bb"]

    def test_segmentation_components(self):
        info = ComponentsInfo(np.arange(1, 3), np.arange(0), {1: [], 2: []})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5], "np", (PerComponent.Yes, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), ([4, 5], "np")]
        assert storage.get_separated() == [[1, 1, 4], [2, 1, 5]]
        assert storage.get_labels() == ["Segmentation component", "aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4], ["test.tif", 2, 1, 5]]
        assert storage.get_labels() == ["File name", "Segmentation component", "aa", "bb"]
        storage["cc"] = [11, 3], "np", (PerComponent.Yes, AreaType.ROI)
        assert list(storage.keys()) == ["File name", "aa", "bb", "cc"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np"), ([11, 3], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4, 11], ["test.tif", 2, 1, 5, 3]]
        assert storage.get_labels() == ["File name", "Segmentation component", "aa", "bb", "cc"]
        assert storage.get_global_names() == ["File name", "aa"]

    def test_mask_components(self):
        info = ComponentsInfo(np.arange(1, 2), np.arange(1, 3), {1: [], 2: []})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5], "np", (PerComponent.Yes, AreaType.Mask)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), ([4, 5], "np")]
        assert storage.get_labels() == ["Mask component", "aa", "bb"]
        assert storage.get_separated() == [[1, 1, 4], [2, 1, 5]]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4], ["test.tif", 2, 1, 5]]
        assert storage.get_labels() == ["File name", "Mask component", "aa", "bb"]
        storage["cc"] = [11, 3], "np", (PerComponent.Yes, AreaType.Mask_without_ROI)
        assert list(storage.keys()) == ["File name", "aa", "bb", "cc"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np"), ([11, 3], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4, 11], ["test.tif", 2, 1, 5, 3]]
        assert storage.get_labels() == ["File name", "Mask component", "aa", "bb", "cc"]

    def test_mask_segmentation_components(self):
        info = ComponentsInfo(np.arange(1, 3), np.arange(1, 3), {1: [1], 2: [2]})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5], "np", (PerComponent.Yes, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), ([4, 5], "np")]
        assert storage.get_separated() == [[1, 1, 4], [2, 1, 5]]
        assert storage.get_labels() == ["Segmentation component", "aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4], ["test.tif", 2, 1, 5]]
        assert storage.get_labels() == ["File name", "Segmentation component", "aa", "bb"]
        storage["cc"] = [11, 3], "np", (PerComponent.Yes, AreaType.Mask)
        assert list(storage.keys()) == ["File name", "aa", "bb", "cc"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5], "np"), ([11, 3], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 1, 4, 11], ["test.tif", 2, 2, 1, 5, 3]]
        assert storage.get_labels() == ["File name", "Segmentation component", "Mask component", "aa", "bb", "cc"]

    def test_mask_segmentation_components2(self):
        info = ComponentsInfo(np.arange(1, 4), np.arange(1, 3), {1: [1], 2: [2], 3: [1]})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5, 6], "np", (PerComponent.Yes, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), ([4, 5, 6], "np")]
        assert storage.get_separated() == [[1, 1, 4], [2, 1, 5], [3, 1, 6]]
        assert storage.get_labels() == ["Segmentation component", "aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5, 6], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4], ["test.tif", 2, 1, 5], ["test.tif", 3, 1, 6]]
        assert storage.get_labels() == ["File name", "Segmentation component", "aa", "bb"]
        storage["cc"] = [11, 3], "np", (PerComponent.Yes, AreaType.Mask)
        assert list(storage.keys()) == ["File name", "aa", "bb", "cc"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5, 6], "np"), ([11, 3], "np")]
        assert storage.get_separated() == [
            ["test.tif", 1, 1, 1, 4, 11],
            ["test.tif", 2, 2, 1, 5, 3],
            ["test.tif", 3, 1, 1, 6, 11],
        ]
        assert storage.get_labels() == ["File name", "Segmentation component", "Mask component", "aa", "bb", "cc"]

    def test_mask_segmentation_components3(self):
        info = ComponentsInfo(np.arange(1, 4), np.arange(1, 3), {1: [1], 2: [2], 3: [1, 2]})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5, 6], "np", (PerComponent.Yes, AreaType.ROI)
        assert list(storage.keys()) == ["aa", "bb"]
        assert list(storage.values()) == [(1, ""), ([4, 5, 6], "np")]
        assert storage.get_separated() == [[1, 1, 4], [2, 1, 5], [3, 1, 6]]
        assert storage.get_labels() == ["Segmentation component", "aa", "bb"]
        storage.set_filename("test.tif")
        assert list(storage.keys()) == ["File name", "aa", "bb"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5, 6], "np")]
        assert storage.get_separated() == [["test.tif", 1, 1, 4], ["test.tif", 2, 1, 5], ["test.tif", 3, 1, 6]]
        assert storage.get_labels() == ["File name", "Segmentation component", "aa", "bb"]
        storage["cc"] = [11, 3], "np", (PerComponent.Yes, AreaType.Mask)
        assert list(storage.keys()) == ["File name", "aa", "bb", "cc"]
        assert list(storage.values()) == [("test.tif", ""), (1, ""), ([4, 5, 6], "np"), ([11, 3], "np")]
        assert storage.get_separated() == [
            ["test.tif", 1, 1, 1, 4, 11],
            ["test.tif", 2, 2, 1, 5, 3],
            ["test.tif", 3, 1, 1, 6, 11],
            ["test.tif", 3, 2, 1, 6, 3],
        ]
        assert storage.get_labels() == ["File name", "Segmentation component", "Mask component", "aa", "bb", "cc"]

    def test_to_dataframe(self):
        info = ComponentsInfo(np.arange(1, 4), np.arange(1, 3), {1: [1], 2: [2], 3: [1, 2]})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5, 6], "np", (PerComponent.Yes, AreaType.ROI)
        df = storage.to_dataframe()
        assert np.all(df.columns == ["aa", "bb (np)"])
        assert np.all(df.index == [1, 2, 3])
        assert np.all(df.values == [[1, 4], [1, 5], [1, 6]])

    def test_to_dataframe_roi_in_multiple_mask_components(self):
        info = ComponentsInfo(np.arange(1, 3), np.arange(1, 3), {1: [1], 2: [1, 2]})
        storage = MeasurementResult(info)
        storage["aa"] = [4, 5], "", (PerComponent.Yes, AreaType.ROI)
        storage["bb"] = [6, 7], "", (PerComponent.Yes, AreaType.Mask)
        df = storage.to_dataframe()
        assert list(df.index) == [1, 2, 2]
        assert np.all(df.values == [[1, 4, 6], [1, 5, 6], [2, 5, 7]])

    def test_mask_aggregation(self):
        info = ComponentsInfo(np.arange(1, 4), np.arange(1, 3), {1: [1], 2: [2], 3: [1]})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5, 8], "np", (PerComponent.Yes, AreaType.ROI)
        df = storage.to_dataframe(True)
        df2 = df.groupby("Mask component").mean()
        assert df2.loc[1]["bb (np)"] == 6

    def test_mask_aggregation_np_mask(self):
        info = ComponentsInfo(np.arange(1, 4), np.arange(0), {1: [], 2: [], 3: []})
        storage = MeasurementResult(info)
        storage["aa"] = 1, "", (PerComponent.No, AreaType.ROI)
        storage["bb"] = [4, 5, 8], "np", (PerComponent.Yes, AreaType.ROI)
        df = storage.to_dataframe(True)
        assert "Mask component" not in df.columns


class TestHaralick:
    def test_base(self):
        data = np.zeros((10, 20, 20), dtype=np.uint8)
        data[1:-1, 3:-3, 3:-3] = 2
        data[1:-1, 4:-4, 4:-4] = 3
        mask = data > 0
        res = Haralick.calculate_property(mask, data, distance=1, feature=HARALIC_FEATURES[0])
        assert res.size == 1

    def test_4d_base(self):
        data = np.zeros((1, 10, 20, 20), dtype=np.uint8)
        data[0, :-1, 3:-3, 3:-3] = 2
        data[0, 1:-1, 4:-4, 4:-4] = 3
        mask = data > 0
        res = Haralick.calculate_property(mask, data, distance=1, feature=HARALIC_FEATURES[0])
        assert res.size == 1

    @pytest.mark.parametrize("feature", HARALIC_FEATURES)
    @pytest.mark.parametrize("distance", range(1, 5))
    def test_variants(self, feature, distance):
        data = np.zeros((10, 20, 20), dtype=np.uint8)
        data[1:-1, 3:-3, 3:-3] = 2
        data[1:-1, 4:-4, 4:-4] = 3
        mask = data > 0
        Haralick.calculate_property(mask, data, distance=distance, feature=feature)

    def test_signed_wide_range(self):
        data = np.zeros((10, 20, 20), dtype=np.int16)
        data[1:-1, 3:-3, 3:-3] = -30000
        data[1:-1, 4:-4, 4:-4] = 10000
        data[1:-1, 6:-6, 6:-6] = 30000
        mask = data != 0
        res = Haralick.calculate_haralick(data, mask, distance=1)
        expected = Haralick.calculate_haralick(data.astype(np.float64), mask, distance=1)
        npt.assert_allclose(res, expected)


class TestRescaleImage:
    @pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
    def test_signed_wide_range(self, dtype):
        """The range of data does not fit in the signed dtype."""
        info = np.iinfo(dtype)
        data = np.array([info.min, info.min // 2, 0, info.max // 2, info.max], dtype=dtype)
        res = _rescale_image(data)
        assert res.dtype == np.uint8
        # truncation to uint8 may lower a value by one
        npt.assert_allclose(res, [0, 63, 127, 190, 254], atol=1)

    @pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32, np.float64])
    def test_narrow_range(self, dtype):
        data = np.array([0, 100, 510, 1000], dtype=dtype)
        npt.assert_array_equal(_rescale_image(data), [0, 25, 129, 254])


@pytest.fixture
def roi_to_roi_extract():
    parameters = LowerThresholdAlgorithm.get_default_values()
    parameters.threshold.values.threshold = 1
    parameters.minimum_size = 1
    parameters.channel = 1
    return ROIExtractionProfile(name="default", algorithm=LowerThresholdAlgorithm.get_name(), values=parameters)


@pytest.mark.parametrize("roi_dist", DistancePoint.__members__.values())
@pytest.mark.parametrize("new_roi_dist", DistancePoint.__members__.values())
class TestDistanceROIROI:
    def test_base(self, roi_dist, new_roi_dist, roi_to_roi_extract):
        data = np.zeros((3, 10, 10, 20), dtype=np.uint8)
        data[0, 2:-2, 2:-2, 2:-12] = 5
        data[1, 2:-2, 2:-2, 12:-2] = 5
        data[2, 2:-2, 2:-2, 2:-2] = 5
        image = Image(data, spacing=(1, 1, 1), axes_order="CZYX")
        roi = (data[0] > 1).astype(np.uint8)
        res = DistanceROIROI.calculate_property(
            channel=data[2],
            image=image,
            area_array=roi,
            profile=roi_to_roi_extract,
            mask=None,
            voxel_size=image.voxel_size,
            result_scalar=1,
            distance_from_new_roi=new_roi_dist,
            distance_to_roi=roi_dist,
        )
        assert res > 0
        data[1, 3:-3, 3:-3, 3:-13] = 5
        image = Image(data, spacing=(1, 1, 1), axes_order="CZYX")
        roi = (data[0] > 1).astype(np.uint8)
        res = DistanceROIROI.calculate_property(
            channel=data[2],
            image=image,
            area_array=roi,
            profile=roi_to_roi_extract,
            mask=None,
            voxel_size=image.voxel_size,
            result_scalar=1,
            distance_from_new_roi=new_roi_dist,
            distance_to_roi=roi_dist,
        )
        assert res == 0

    def test_base_2d(self, roi_dist, new_roi_dist, roi_to_roi_extract):
        data = np.zeros((3, 10, 20), dtype=np.uint8)
        data[0, 2:-2, 2:-12] = 5
        data[1, 2:-2, 12:-2] = 5
        data[2, 2:-2, 2:-2] = 5
        image = Image(data, spacing=(1, 1, 1), axes_order="CYX")
        roi = (data[:1] > 1).astype(np.uint8)
        res = DistanceROIROI.calculate_property(
            channel=data[2:3],
            image=image,
            area_array=roi,
            profile=roi_to_roi_extract,
            mask=None,
            voxel_size=image.voxel_size,
            result_scalar=1,
            distance_from_new_roi=new_roi_dist,
            distance_to_roi=roi_dist,
        )
        assert res > 0


class TestROINeighbourhoodROI:
    def test_base(self, roi_to_roi_extract):
        data = np.zeros((3, 10, 10, 20), dtype=np.uint8)
        data[0, 2:-2, 2:-2, 2:-12] = 5
        data[1, 2:-2, 2:-2, 12:-2] = 5
        data[2, 2:-2, 2:-2, 2:-2] = 5
        image = Image(data, spacing=(100 * (10**-9),) * 3, axes_order="CZYX")
        roi = (data[0] > 1).astype(np.uint8)
        kwargs = {
            "image": image,
            "area_array": roi,
            "profile": roi_to_roi_extract,
            "mask": None,
            "voxel_size": image.voxel_size,
            "distance": 100,
            "units": Units.nm,
        }
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 0
        kwargs["distance"] = 1000
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 1
        data[1, 3:-3, 3:-3, 3:10] = 5
        image = Image(data, spacing=(100 * (10**-9),) * 3, axes_order="CZYX")
        kwargs["image"] = image
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 2
        kwargs["distance"] = 100
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 1

    def test_base2d(self, roi_to_roi_extract):
        data = np.zeros((3, 10, 20), dtype=np.uint8)
        data[0, 2:-2, 2:-12] = 5
        data[1, 2:-2, 12:-2] = 5
        data[2, 2:-2, 2:-2] = 5
        image = Image(data, spacing=(100 * (10**-9),) * 2, axes_order="CYX")
        roi = (data[:1] > 1).astype(np.uint8)
        kwargs = {
            "image": image,
            "area_array": roi,
            "profile": roi_to_roi_extract,
            "mask": None,
            "voxel_size": image.voxel_size,
            "distance": 100,
            "units": Units.nm,
        }
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 0
        kwargs["distance"] = 1000
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 1
        data[1, 3:-3, 3:10] = 5
        image = Image(data, spacing=(100 * (10**-9),) * 2, axes_order="CYX")
        kwargs["image"] = image
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 2
        kwargs["distance"] = 100
        assert ROINeighbourhoodROI.calculate_property(**kwargs) == 1


@pytest.mark.parametrize("method", MEASUREMENT_DICT.values())
@pytest.mark.parametrize("dtype", [float, int, np.uint8, np.uint16, np.uint32, np.float16, np.float32])
def test_all_methods(method, dtype):
    data = np.zeros((10, 20, 20), dtype=dtype)
    data[1:-1, 3:-3, 3:-3] = 2
    data[1:-1, 4:-4, 4:-4] = 3
    roi = (data > 2).astype(np.uint8)
    mask = (data > 0).astype(np.uint8)
    roi_info = ROIInfo(roi)
    image = Image(data, spacing=(1, 1, 1), axes_order="ZYX")

    res = method.calculate_property(
        image=image,
        area_array=roi,
        mask=mask,
        channel=data,
        channel_num=0,
        channel_0=data,
        channel_1=data,
        voxel_size=(1, 1, 1),
        result_scalar=1,
        roi_alternative={},
        roi_annotation={},
        bounds_info=roi_info.bound_info,
        _component_num=1,
        **dict(method.get_default_values()),
    )
    if "str" not in str(method.get_units(3)):
        float(res)


@pytest.mark.parametrize(
    "method",
    (
        x
        for x in MEASUREMENT_DICT.values()
        if x.get_starting_leaf().per_component is None and "str" not in str(x.get_units(3))
    ),
)
@pytest.mark.parametrize("area", [AreaType.ROI, AreaType.Mask])
def test_per_component(method, area):
    data = np.zeros((10, 20, 20, 2), dtype=np.uint8)
    data[1:-1, 3:-3, 3:-3] = 2
    data[1:-1, 4:-4, 4:-4] = 3
    data[1:-1, 6, 6] = 5
    roi = (data[..., 0] > 2).astype(np.uint8)
    mask = (data[..., 0] > 0).astype(np.uint8)
    image = Image(data, spacing=(10**-8,) * 3, axes_order="ZYXC")
    image.set_mask(mask, axes="ZYX")

    statistics = [
        MeasurementEntry(
            name="Measurement",
            calculation_tree=method.get_starting_leaf().replace_(
                per_component=PerComponent.No, area=area, parameters=method.get_default_values()
            ),
        ),
        MeasurementEntry(
            name="Measurement per component",
            calculation_tree=method.get_starting_leaf().replace_(
                per_component=PerComponent.Yes, area=area, parameters=method.get_default_values()
            ),
        ),
    ]
    profile = MeasurementProfile(name="statistic", chosen_fields=statistics)
    result = profile.calculate(
        image,
        0,
        roi,
        result_units=Units.nm,
    )
    assert len(result["Measurement per component"][0]) == 1
    assert isinstance(result["Measurement"][0], (float, int, np.floating, np.integer))
    assert isclose(result["Measurement per component"][0][0], result["Measurement"][0])


@pytest.mark.parametrize("method", CorrelationEnum.__members__.values())
@pytest.mark.parametrize("randomize", [True, False])
def test_colocalization(method, randomize):
    area_array = np.ones((10, 10))
    data = np.random.RandomState(10).rand(10, 10)
    factor = 0.5 if method == CorrelationEnum.intensity else 1
    value = ColocalizationMeasurement.calculate_property(
        area_array=area_array,
        channel_0=data,
        channel_1=data,
        colocalization=method,
        randomize=randomize,
    )
    assert value == factor or randomize
    value = ColocalizationMeasurement.calculate_property(
        area_array=area_array,
        channel_0=data,
        channel_1=data * 100,
        colocalization=method,
        randomize=randomize,
    )
    assert isclose(value, factor) or randomize

    value = ColocalizationMeasurement.calculate_property(
        area_array=area_array,
        channel_0=data,
        channel_1=data + 100,
        colocalization=method,
        randomize=randomize,
    )

    assert isclose(value, factor) or (method == CorrelationEnum.manders and value < 1) or randomize

    value = ColocalizationMeasurement.calculate_property(
        area_array=area_array,
        channel_0=data,
        channel_1=-data,
        colocalization=method,
        randomize=randomize,
    )
    assert value == -factor or randomize


def test_per_mask_component():
    data = np.zeros((10, 20, 20), dtype=np.uint8)
    data[2:-2, 2:-12, 2:-12] = 1
    data[2:-2, 12:-2, 2:-12] = 2
    data[2:-2, 2:-12, 12:-2] = 3
    data[2:-2, 12:-2, 12:-2] = 4
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[2:-2, 2:-2, 2:-12] = 1
    mask[2:-2, 2:-2, 12:-2] = 2
    image = Image(data, spacing=(10**-8,) * 3, axes_order="ZYX", mask=mask)
    profile = MeasurementProfile(
        name="test",
        chosen_fields=[
            MeasurementEntry(
                name="Volume",
                calculation_tree=Leaf(name=Volume.get_name(), area=AreaType.ROI, per_component=PerComponent.No),
            ),
            MeasurementEntry(
                name="Volume per component",
                calculation_tree=Leaf(name=Volume.get_name(), area=AreaType.ROI, per_component=PerComponent.Yes),
            ),
            MeasurementEntry(
                name="Volume per mask component",
                calculation_tree=Leaf(
                    name=Volume.get_name(), area=AreaType.ROI, per_component=PerComponent.Per_Mask_component
                ),
            ),
            MeasurementEntry(
                name="Mask Volume per component",
                calculation_tree=Leaf(name=Volume.get_name(), area=AreaType.Mask, per_component=PerComponent.Yes),
            ),
        ],
        name_prefix="",
    )
    result = profile.calculate(image=image, channel_num=0, roi=data, result_units=Units.nm)
    assert len(result) == 4
    assert isinstance(result["Volume"][0], float)
    assert isinstance(result["Volume per component"][0], list)
    assert len(result["Volume per component"][0]) == 4
    assert len(result["Volume per mask component"][0]) == 2
    assert len(result["Mask Volume per component"][0]) == 2
    assert np.isclose(result["Volume"][0], result["Volume per component"][0][0] * 4)
    assert np.isclose(result["Volume"][0], result["Volume per mask component"][0][0] * 2)
    df = result.to_dataframe(all_components=True)
    assert len(df) == 4
    assert df["Mask component"][1] == df["Mask component"][2] == 1
    assert df["Mask component"][3] == df["Mask component"][4] == 2
    assert df["Volume (nm**3)"][1] == df["Volume (nm**3)"][2] == df["Volume (nm**3)"][3] == df["Volume (nm**3)"][4]
