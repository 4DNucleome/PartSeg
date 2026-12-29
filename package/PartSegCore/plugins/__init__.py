import importlib
import itertools
import pkgutil
import typing
from collections.abc import Iterator
from importlib.metadata import EntryPoint, entry_points
from types import ModuleType


def iter_entrypoints(group: str) -> Iterator[EntryPoint]:
    return itertools.chain(
        entry_points().select(group=group),
        entry_points().select(group=group.lower()),
    )


def get_plugins() -> list[ModuleType]:
    packages = pkgutil.iter_modules(__path__, f"{__name__}.")
    packages2 = iter_entrypoints("PartSegCore.plugins")
    return [importlib.import_module(el.name) for el in packages] + [el.load() for el in packages2]


plugins_loaded: set[str] = set()


def register() -> None:
    for el in get_plugins():
        if hasattr(el, "register") and el.__name__ not in plugins_loaded:
            if not isinstance(el.register, typing.Callable):  # pragma: no cover
                raise TypeError(f"Plugin {el.__name__} has no register method")
            el.register()
            plugins_loaded.add(el.__name__)


def register_if_need() -> None:
    if len(plugins_loaded) == 0:
        register()
