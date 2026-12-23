import pytest

from PartSeg.common_gui.channel_control import ColorComboBoxGroup
from PartSeg.common_gui.universal_gui_part import EnumComboBox
from PartSegCore.universal_const import Units


def test_settings_segmentation_deprecated(base_settings):
    with pytest.deprecated_call(match="segmentation parameter is renamed to roi") as record:
        base_settings.segmentation  # noqa: B018
    assert record[0].filename == __file__
    with pytest.deprecated_call(match="segmentation info parameter is renamed to roi") as record:
        base_settings.segmentation_info  # noqa: B018
    assert record[0].filename == __file__


def test_settings_channel_info_deprecated(base_settings):
    with pytest.deprecated_call(match="set_channel_info is deprecated") as record:
        base_settings.set_channel_info("test", 0, "red")
    assert record[0].filename == __file__
    with pytest.deprecated_call(match="get_channel_info is deprecated") as record:
        assert base_settings.get_channel_info("test", 0) == "red"
    assert record[0].filename == __file__


def test_settings_add_load_files_history_deprecated(base_settings, tmp_path):
    with pytest.warns(FutureWarning, match="`add_load_files_history` is deprecated") as record:
        base_settings.add_load_files_history([tmp_path / "test.tif"], "test")
    assert record[0].filename == __file__
    assert base_settings.get_last_files()[0] == [[tmp_path / "test.tif"], "test"]


def test_part_settings_segmentation_dicts_deprecated(part_settings):
    with pytest.deprecated_call(match="segmentation_pipelines is deprecated") as record:
        assert part_settings.segmentation_pipelines is part_settings.roi_pipelines
    assert record[0].filename == __file__
    with pytest.deprecated_call(match="segmentation_profiles is deprecated") as record:
        assert part_settings.segmentation_profiles is part_settings.roi_profiles
    assert record[0].filename == __file__


def test_color_combo_box_group_name_deprecated(qtbot, base_settings):
    box = ColorComboBoxGroup(base_settings, "test", height=30)
    qtbot.addWidget(box)
    with pytest.deprecated_call(match="name is deprecated") as record:
        assert box.name == "test"
    assert record[0].filename == __file__


def test_enum_combo_box_deprecated(qtbot):
    with pytest.deprecated_call(match="EnumComboBox is deprecated") as record:
        widget = EnumComboBox(Units)
    qtbot.addWidget(widget)
    assert record[0].filename == __file__
    assert widget.get_value() == Units.mm
