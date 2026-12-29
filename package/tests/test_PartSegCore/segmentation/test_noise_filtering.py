import numpy as np
import numpy.testing as npt
import pytest

from PartSegCore.segmentation.noise_filtering import (
    DimensionType,
    NoiseFilterSelection,
    calculate_operation_radius,
)


@pytest.mark.parametrize(
    ("spacing", "dimension_type", "expected"),
    [
        ((1, 2, 2), DimensionType.Layer, [4, 4]),
        ((5, 2, 2), DimensionType.Layer, [4, 4]),
        ((1, 2, 4), DimensionType.Layer, [4, 2]),
        ((2, 2), DimensionType.Layer, [4, 4]),
        ((1, 2, 2), DimensionType.Stack, [4, 2, 2]),
        ((2, 2, 2), DimensionType.Stack, [4, 4, 4]),
    ],
)
def test_calculate_operation_radius(spacing, dimension_type, expected):
    assert calculate_operation_radius(4, spacing, dimension_type) == expected


@pytest.mark.parametrize("name", ["Gauss", "Median", "Bilateral"])
def test_layer_filter_ignore_z_spacing(name):
    data = np.random.default_rng(1).integers(0, 100, size=(3, 20, 20)).astype(np.float32)
    algorithm = NoiseFilterSelection[name]
    arguments = algorithm.__argument_class__(dimension_type=DimensionType.Layer, radius=4)
    expected = algorithm.noise_filter(data, (2, 2, 2), arguments)
    assert not np.allclose(expected, data)
    for z_spacing in (1, 5):
        npt.assert_array_equal(algorithm.noise_filter(data, (z_spacing, 2, 2), arguments), expected)
