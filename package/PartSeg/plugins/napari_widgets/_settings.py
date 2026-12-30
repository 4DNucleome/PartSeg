import os
from typing import Any

from magicgui.widgets import Container, create_widget
from napari.layers import Layer
from platformdirs import user_config_dir

from PartSeg._roi_analysis.partseg_settings import PartSettings
from PartSeg.common_backend import napari_get_settings
from PartSegCore import Units
from PartSegCore.json_hooks import PartSegEncoder
from PartSegCore.universal_const import LayerNamingFormat

_SETTINGS = None


class PartSegNapariEncoder(PartSegEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, Layer):
            return o.name
        return super().default(o)


class PartSegNapariSettings(PartSettings):
    json_encoder_class = PartSegNapariEncoder

    @property
    def io_units(self) -> Units:
        return self.get("io_units", Units.nm)

    @io_units.setter
    def io_units(self, value: Units) -> None:
        self.set("io_units", value)

    @property
    def layer_naming_format(self) -> LayerNamingFormat:
        return self.get("layer_naming_format", LayerNamingFormat.channel_only)

    @layer_naming_format.setter
    def layer_naming_format(self, value: LayerNamingFormat) -> None:
        self.set("layer_naming_format", value)


def get_settings() -> PartSegNapariSettings:
    global _SETTINGS  # noqa: PLW0603  # pylint: disable=global-statement
    if _SETTINGS is None:
        napari_settings = napari_get_settings()
        if napari_settings.config_path is not None:
            save_path = os.path.dirname(napari_settings.config_path)
        else:
            save_path = user_config_dir("napari", False)  # pragma: no cover
        _SETTINGS = PartSegNapariSettings(os.path.join(save_path, "PartSeg_napari_plugins"))
        _SETTINGS.load()
    return _SETTINGS


class SettingsEditor(Container):
    def __init__(self) -> None:
        super().__init__()
        self.settings = get_settings()
        self.units_select = create_widget(self.settings.io_units, annotation=Units, label="Units for io")
        self.units_select.changed.connect(self.units_selection_changed)
        self.settings.connect_("io_units", self.units_changed)
        self.append(self.units_select)
        self.layer_naming_select = create_widget(
            self.settings.layer_naming_format, annotation=LayerNamingFormat, label="Format for Layer Name"
        )
        self.layer_naming_select.changed.connect(self.layer_naming_format_selection_changed)
        self.settings.connect_("layer_naming_format", self.layer_naming_format_changed)
        self.append(self.layer_naming_select)

    def units_selection_changed(self, value: Units) -> None:
        self.settings.io_units = value
        self.settings.dump()

    def units_changed(self) -> None:
        self.units_select.value = self.settings.io_units

    def layer_naming_format_selection_changed(self, value: LayerNamingFormat) -> None:
        self.settings.layer_naming_format = value
        self.settings.dump()

    def layer_naming_format_changed(self) -> None:
        self.layer_naming_select.value = self.settings.layer_naming_format
