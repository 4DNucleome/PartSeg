import numpy as np
import pytest

from PartSegCore.segmentation.mu_mid_point import MuMidSelection


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("Mean bound", {}, 15),
        ("Percent from lower bound", {"percent": 20}, 12),
        ("Mean pixel value", {}, 4),
        ("Median pixel value", {}, 3),
        ("Quantile pixel value", {"quantile": 100}, 8),
        ("Quantile pixel value", {"quantile": 50}, 3),
    ],
)
def test_mu_mid_value(name, arguments, expected):
    sprawl_area = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    # value outside sprawl area should be ignored
    data = np.array([[100, 1], [3, 8]], dtype=np.uint8)
    assert MuMidSelection[name].value(sprawl_area, data, 10, 20, arguments) == pytest.approx(expected)
