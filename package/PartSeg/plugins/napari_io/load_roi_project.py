import functools
import os.path
from collections.abc import Callable

from PartSeg.plugins.napari_io.loader import LayerData, partseg_loader
from PartSegCore.analysis.load_functions import LoadProject


def napari_get_reader(path: str) -> Callable[[str], list[LayerData] | None] | None:
    return next(
        (
            functools.partial(partseg_loader, LoadProject)
            for extension in LoadProject.get_extensions()
            if path.endswith(extension) and os.path.exists(LoadProject.get_next_file([path]))
        ),
        None,
    )
