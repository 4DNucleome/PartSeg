from __future__ import annotations

import logging
import re
import typing
import warnings
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from functools import wraps
from itertools import cycle, zip_longest
from pathlib import Path  # noqa: TC003  # runtime import is required by `typing.get_type_hints`

import numpy as np
import numpy.typing as npt
from typing_extensions import deprecated

from PartSegImage.channel_class import Channel

Spacing = tuple[float | int, ...]
_IMAGE_DATA: typing.TypeAlias = list[np.ndarray] | np.ndarray

_DEF: typing.Any = object()

P = typing.ParamSpec("P")
T = typing.TypeVar("T")
ScalarT = typing.TypeVar("ScalarT", bound=np.generic)
ShapeT = typing.TypeVar("ShapeT", bound=tuple[int, ...])

ColorMapArray: typing.TypeAlias = np.ndarray[tuple[typing.Literal[3, 4], *tuple[int, ...]], np.dtype[np.uint8]]
"""Single RGB(A) color, shape ``(3 | 4,)``, or a colormap with a color per column, shape ``(3 | 4, N)``."""
ColorMap: typing.TypeAlias = str | ColorMapArray | Sequence[int] | Sequence[Sequence[int]]
"""Color name, hex code, or anything convertible to :py:data:`ColorMapArray`."""

MaskInput: typing.TypeAlias = np.ndarray[tuple[int, int, *tuple[int, ...]], np.dtype[np.integer | np.bool_]]
"""Mask provided by user. At least ``YX``, as axes of size one may be omitted."""
ImageShape: typing.TypeAlias = tuple[int, int, int, int, *tuple[int, ...]]
"""
Shape of array with all axes from :py:attr:`Image.array_axis_order`.
These are ``T``, ``Z``, ``Y`` and ``X``, but a subclass may define additional ones.
"""
MaskArray: typing.TypeAlias = np.ndarray[ImageShape, np.dtype[np.unsignedinteger]]
"""Mask stored in :py:class:`Image`."""
TiffArrayShape: typing.TypeAlias = tuple[int, int, int, int, int]
"""Shape of array in the ``TZCYX`` order, used for saving."""
FRAME_THICKNESS = 2

DEFAULT_SCALE_FACTOR = 10**9


CH_PAR: dict[str, bool] = {"kw_only": True, "slots": True}


@dataclass(**CH_PAR)
class ChannelInfo:
    name: str
    color_map: ColorMap | None = None
    contrast_limits: tuple[float, float] | None = None


@dataclass(**CH_PAR)
class ChannelInfoFull:
    """Full channel information used in :py:class:`.Image`."""

    name: str
    color_map: str | ColorMapArray
    contrast_limits: tuple[float, float]

    if typing.TYPE_CHECKING:
        # `__post_init__` normalizes color_map, so constructor accepts more types than are stored.
        def __init__(self, *, name: str, color_map: ColorMap, contrast_limits: tuple[float, float]) -> None: ...

    def __post_init__(self) -> None:
        """Normalize color_map to numpy array if it is not string."""
        if not isinstance(self.color_map, (str, np.ndarray)):
            self.color_map = np.array(self.color_map, dtype=np.uint8)
        if isinstance(self.color_map, np.ndarray):
            if self.color_map.dtype != np.uint8:
                message = f"Colormap as array need to be uint8, not {self.color_map.dtype}"
                raise ValueError(message)
            if self.color_map.ndim in {1, 2}:
                if self.color_map.shape[0] not in {3, 4}:
                    message = f"Color map need to have 3 or 4 elements (RGB or RGBA), not {self.color_map.shape}"
                    raise ValueError(message)
            else:
                message = f"Colormap as sequence need to be 1d or 2d array, not {self.color_map.shape}"
                raise ValueError(message)


def minimal_dtype(val: int) -> type[np.uint8 | np.uint16 | np.uint32]:
    """
    Calculate minimal type to handle value in array.

    :param val: maximum value which need to be stored in array
    :return: minimal dtype to handle given value
    """
    if val < 250:
        return np.uint8
    return np.uint16 if val < 2**16 - 5 else np.uint32


@typing.overload
def reduce_array(
    array: np.ndarray[ShapeT, np.dtype[np.integer]],
    components: Collection[int] | None = ...,
    max_val: int | np.integer | None = ...,
    dtype: None = ...,
) -> np.ndarray[ShapeT, np.dtype[np.unsignedinteger]]: ...


@typing.overload
def reduce_array(
    array: np.ndarray[ShapeT, np.dtype[np.integer]],
    components: Collection[int] | None = ...,
    max_val: int | np.integer | None = ...,
    *,
    dtype: type[ScalarT] | np.dtype[ScalarT],
) -> np.ndarray[ShapeT, np.dtype[ScalarT]]: ...


@typing.overload
def reduce_array(
    array: np.ndarray[ShapeT, np.dtype[np.integer]],
    components: Collection[int] | None = ...,
    max_val: int | np.integer | None = ...,
    dtype: npt.DTypeLike | None = ...,
) -> np.ndarray[ShapeT, np.dtype[typing.Any]]: ...


def reduce_array(
    array: np.ndarray[ShapeT, np.dtype[np.integer]],
    components: Collection[int] | None = None,
    max_val: int | np.integer | None = None,
    dtype: npt.DTypeLike | None = None,
) -> np.ndarray[ShapeT, np.dtype[typing.Any]]:
    """
    Relabel components from 1 to components_num with keeping order.

    :param array: array to relabel, deed to be integer type
    :param components: components to be keep, if None then all will be keep
    :param max_val: number of maximum component in array, if absent then will be calculated
        (to reduce whole array processing)
    :param dtype: type of returned array if no then minimal type is calculated
    :return: relabeled array, in the same shape as the input array
    """
    # this function minimal dtype is np.uint8 so there is no need to do calculation.
    if components is None:
        components = np.unique(array.flat)
        if max_val is None:
            max_val = np.max(components)

    if max_val is None:
        max_val = np.max(array)

    translate = np.zeros(max_val + 1, dtype=dtype or minimal_dtype(len(components) + 1))

    for i, val in enumerate(sorted(components), start=0 if 0 in components else 1):
        translate[val] = i

    return translate[array]


def rename_argument(from_name: str, to_name: str, since_version: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def decorator(fun: Callable[P, T]) -> Callable[P, T]:
        @wraps(fun)
        def _fun(*args: P.args, **kwargs: P.kwargs) -> T:
            if from_name in kwargs:
                warnings.warn(
                    f"Argument {from_name} is deprecated since {since_version}. Use {to_name} instead",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[to_name] = kwargs.pop(from_name)
            return fun(*args, **kwargs)

        return _fun

    return decorator


def positional_to_named(fun: Callable[P, T]) -> Callable[P, T]:
    @wraps(fun)
    def _fun(*args: P.args, **kwargs: P.kwargs) -> T:
        if len(args) > 2:
            warnings.warn(
                "Since PartSeg 0.15.4 all arguments, except first one, should be named",
                DeprecationWarning,
                stacklevel=2,
            )

        new_kwargs = dict(
            zip(
                (
                    "spacing",
                    "file_path",
                    "mask",
                    "default_coloring",
                    "ranges",
                    "axes_order",
                    "shift",
                    "name",
                    "metadata_dict",
                ),
                args[2:],
                strict=False,
                # start from 2 because first two arguments are self and data
            )
        )

        kwargs.update(new_kwargs)

        return fun(*args[:2], **kwargs)  # type: ignore[arg-type]

    return _fun


def merge_into_channel_info(fun: Callable[P, None]) -> Callable[P, None]:
    @wraps(fun)
    def _fun(*args: P.args, **kwargs: P.kwargs) -> None:
        if "channel_info" in kwargs:
            fun(*args, **kwargs)
            return None
        channel_names: typing.Any = kwargs.pop("channel_names", [])
        default_coloring: typing.Any = kwargs.pop("default_coloring", [])
        ranges: typing.Any = kwargs.pop("ranges", [])
        if any([channel_names, default_coloring, ranges]):
            if isinstance(channel_names, str):
                channel_names = [channel_names]
            if channel_names is None:
                channel_names = []
            if default_coloring is None:
                default_coloring = []
            if ranges is None:
                ranges = []
            warnings.warn(
                "Using channel_names, default_coloring and ranges is deprecated since PartSeg 0.15.4",
                DeprecationWarning,
                stacklevel=2,
            )
            channel_info = [
                ChannelInfo(name=name, color_map=color, contrast_limits=contrast_limits)
                for name, color, contrast_limits in zip_longest(channel_names, default_coloring, ranges)
            ]
            kwargs["channel_info"] = channel_info
        return fun(*args, **kwargs)

    return _fun


class Image:
    """
    Base class for Images used in PartSeg.

    :param data: 5-dim array with order: time, z, y, x, channel
    :param spacing: spacing for z, y, x
    :param time_increment: time between consecutive time points, in seconds
    :param file_path: path to image on disc
    :param mask: mask array in shape z,y,x
    :param channel_info: list of metadata stored per channel
    :param axes_order: allow to create Image object form data with different axes order, or missed axes
    :param shift: position offset for z, y, x, in the same units as spacing (meters)
    :param name: name of image
    :param metadata_dict: additional metadata, stored in `metadata` attribute

    :cvar str ~.axis_order: internal order of axes

    It is prepared for subclassing with changed internal order. Eg:

    >>> class ImageJImage(Image):
    >>>     axis_order = "TZCYX"

    """

    _image_spacing: Spacing
    axis_order = "CTZYX"
    array_axis_order: str

    def __new__(cls, *args: typing.Any, **kwargs: typing.Any) -> typing.Self:
        if hasattr(cls, "return_order"):  # pragma: no cover
            warnings.warn("Using return_order is deprecated since PartSeg 0.11.0", DeprecationWarning, stacklevel=2)
            cls.axis_order = cls.return_order  # type: ignore[attr-defined]
        cls.array_axis_order = cls.axis_order.replace("C", "")
        return super().__new__(cls)

    @positional_to_named
    @rename_argument("image_spacing", "spacing", "0.15.4")
    @merge_into_channel_info
    def __init__(
        self,
        data: _IMAGE_DATA,
        *,
        spacing: Sequence[float],
        time_increment: float = 1.0,
        file_path: str | Path | None = None,
        mask: MaskInput | None = None,
        channel_info: Sequence[ChannelInfo | ChannelInfoFull] | None = None,
        axes_order: str | None = None,
        shift: Sequence[float] | None = None,
        name: str = "",
        metadata_dict: dict[str, typing.Any] | None = None,
    ) -> None:
        # TODO add time distance to image spacing
        if axes_order is None:  # pragma: no cover
            warnings.warn(
                f"axes_order should be provided, Currently it uses {self.__class__}.axis_order",
                category=DeprecationWarning,
                stacklevel=2,
            )
            axes_order = self.axis_order
        self._check_data_dimensionality(data, axes_order)
        if not isinstance(spacing, tuple):
            spacing = tuple(spacing)
        self._channel_arrays = self._split_data_on_channels(data, axes_order)
        self._image_spacing = (1.0,) * (3 - len(spacing)) + spacing
        self._image_spacing = tuple(el if el > 0 else 10**-6 for el in self._image_spacing)
        self._time_increment = 1.0
        self.time_increment = time_increment

        self._shift: Spacing = tuple(shift) if shift is not None else (0,) * len(self._image_spacing)
        self.name = name

        self.file_path = file_path

        self._mask_array: MaskArray | None = self._fit_mask(mask, data, axes_order)
        self._channel_info = self._adjust_channel_info(channel_info, self._channel_arrays)
        self.metadata: dict[str, typing.Any] = dict(metadata_dict) if metadata_dict is not None else {}

    @staticmethod
    def _adjust_channel_info(
        channel_info: Sequence[ChannelInfo | ChannelInfoFull] | None,
        channel_array: Sequence[np.ndarray],
        default_colors: Iterable[str] = ("red", "blue", "green", "yellow", "magenta", "cyan"),
    ) -> list[ChannelInfoFull]:
        default_colors = cycle(default_colors)
        if channel_info is None:
            ranges = [(np.min(x), np.max(x)) for x in channel_array]
            return [
                ChannelInfoFull(name=f"channel {i}", color_map=x[0], contrast_limits=x[1])
                for i, x in enumerate(zip(default_colors, ranges, strict=False), start=1)
            ]

        channel_info = channel_info[: len(channel_array)]

        res = [
            ChannelInfoFull(
                name=ch_inf.name or f"channel {i + 1}",
                color_map=(
                    ch_inf.color_map if ch_inf.color_map is not None else next(default_colors)  # skipcq: PTC-W0063
                ),
                contrast_limits=(
                    ch_inf.contrast_limits
                    if ch_inf.contrast_limits is not None
                    else (np.min(channel_array[i]), np.max(channel_array[i]))
                ),
            )
            for i, ch_inf in enumerate(channel_info)
        ]
        res.extend(
            ChannelInfoFull(
                name=f"channel {i + 1}",
                color_map=next(default_colors),  # skipcq: PTC-W0063
                contrast_limits=(np.min(arr), np.max(arr)),
            )
            for i, arr in enumerate(channel_array[len(res) :], start=len(channel_info))
        )
        return res

    @staticmethod
    def _check_data_dimensionality(data: _IMAGE_DATA, axes_order: str) -> None:
        if (isinstance(data, list) and any(x.ndim + 1 != len(axes_order) for x in data)) or (
            not isinstance(data, list) and data.ndim != len(axes_order)
        ):
            if isinstance(data, list):
                ndim = ", ".join([f"{x.ndim} + 1" for x in data])
            else:
                ndim = str(data.ndim)
            raise ValueError(
                "Data should have same number of dimensions "
                f"like length of axes_order (axis :{len(axes_order)}, ndim: {ndim}"
            )

    def _fit_mask(self, mask: MaskInput | None, data: _IMAGE_DATA, axes_order: str) -> MaskArray | None:
        mask_array = self._prepare_mask(mask, data, axes_order)
        if mask_array is not None:
            mask_array = self.fit_mask_to_image(mask_array)
        return mask_array

    @classmethod
    def _prepare_mask(
        cls, mask: MaskInput | None, data: _IMAGE_DATA, axes_order: str
    ) -> npt.NDArray[np.integer | np.bool_] | None:
        if mask is None:
            return None

        if isinstance(data, list):
            data_shape = list(data[0].shape)
        else:
            data_shape = list(data.shape)
            with suppress(ValueError):
                data_shape.pop(axes_order.index("C"))

        mask = cls._fit_array_to_image(data_shape, mask)
        return cls.reorder_axes(mask, axes_order.replace("C", ""))

    @classmethod
    def _split_data_on_channels(
        cls, data: _IMAGE_DATA, axes_order: str
    ) -> list[np.ndarray[ImageShape, np.dtype[typing.Any]]]:
        if isinstance(data, list) and not axes_order.startswith("C"):  # pragma: no cover
            raise ValueError("When passing data as list of numpy arrays then Channel must be first axis.")
        if "C" not in axes_order:
            if not isinstance(data, np.ndarray):  # pragma: no cover
                raise TypeError("If `axes_order` does not contain `C` then data must be numpy array.")
            return [cls.reorder_axes(data, axes_order)]
        if axes_order.startswith("C"):
            if isinstance(data, list):
                dtype = np.result_type(*data)
                return [cls.reorder_axes(x, axes_order[1:]).astype(dtype) for x in data]
            return [cls.reorder_axes(x, axes_order[1:]) for x in data]

        if not isinstance(data, np.ndarray):
            raise TypeError("If `data` is list of arrays then `axes_order` must start with `C`")  # pragma: no cover
        pos: list[slice | int] = [slice(None) for _ in range(data.ndim)]
        c_pos = axes_order.index("C")
        res = []
        for i in range(data.shape[c_pos]):
            pos[c_pos] = i
            res.append(cls.reorder_axes(data[tuple(pos)], axes_order.replace("C", "")))
        return res

    @staticmethod
    def _merge_channel_names(base_channel_names: list[str], new_channel_names: Iterable[str]) -> list[str]:
        base_channel_names = base_channel_names[:]
        reg = re.compile(r"channel \d+")
        for name in new_channel_names:
            match = reg.match(name)
            new_name = name
            base_name = name
            if match and base_name in base_channel_names:
                new_name = f"channel {len(base_channel_names) + 1}"
            i = 1
            while new_name in base_channel_names:
                new_name = f"{base_name} ({i})"
                i += 1
                if i > 10000:  # pragma: no cover
                    raise ValueError("fail when try to fix channel name")
            base_channel_names.append(new_name)
        return base_channel_names

    @property
    def channel_info(self) -> list[ChannelInfoFull]:
        return [copy(x) for x in self._channel_info]

    @property
    def ranges(self) -> list[tuple[float, float]]:
        return [x.contrast_limits for x in self._channel_info]

    @property
    def default_coloring(self) -> list[str | ColorMapArray]:
        return [x.color_map for x in self._channel_info]

    def merge(self, image: Image, axis: str) -> typing.Self:
        """
        Produce new image merging image data along given axis. All metadata
        are obtained from self.

        :param Image image: Image to be merged
        :param str axis: name of axis, single letter from :py:attr:`axis_order`
        :return: New image produced from merge
        :rtype: Image
        """
        if axis == "C":
            data = self._image_data_normalize(
                self._channel_arrays + [self.reorder_axes(x, image.array_axis_order) for x in image._channel_arrays]
            )
            channel_names = self._merge_channel_names(self.channel_names, image.channel_names)
            color_map = self.default_coloring + image.default_coloring
        else:
            index = self.array_axis_order.index(axis)
            data = self._image_data_normalize(
                [
                    np.concatenate((x, self.reorder_axes(y, image.array_axis_order)), axis=index)
                    for x, y in zip(self._channel_arrays, image._channel_arrays, strict=True)
                ]
            )
            channel_names = self.channel_names
            color_map = self.default_coloring

        return self.substitute(
            data=data, ranges=self.ranges + image.ranges, channel_names=channel_names, default_coloring=color_map
        )

    @property
    def channel_names(self) -> list[str]:
        return [x.name for x in self._channel_info]

    @property
    @deprecated("channel_pos is deprecated and code its using may not work properly", category=FutureWarning)
    def channel_pos(self) -> int:  # pragma: no cover
        """Channel axis. Need to have 'C' in :py:attr:`axis_order`."""
        return self.axis_order.index("C")

    @property
    def x_pos(self) -> int:
        return self.array_axis_order.index("X")

    @property
    def y_pos(self) -> int:
        return self.array_axis_order.index("Y")

    @property
    def time_pos(self) -> int:
        """Time axis. Need to have 'T' in :py:attr:`axis_order`."""
        return self.array_axis_order.index("T")

    @property
    def stack_pos(self) -> int:
        """Stack axis. Need to have 'Z' in :py:attr:`axis_order`."""
        return self.array_axis_order.index("Z")

    @property
    def dtype(self) -> np.dtype:
        """Dtype of image array."""
        return self._channel_arrays[0].dtype

    @staticmethod
    def _reorder_axes(array: npt.NDArray[ScalarT], input_axes: str, return_axes: str) -> npt.NDArray[ScalarT]:
        if array.ndim != len(input_axes):
            raise ValueError(f"array.ndim ({array.ndim}) need to be equal to length of axes ('{input_axes}')")
        if input_axes == return_axes:
            return array
        mapping_dict = {v: i for i, v in enumerate(return_axes)}
        if array.ndim < len(return_axes):
            array = array.reshape(array.shape + (1,) * (len(return_axes) - array.ndim))
        new_positions = [mapping_dict[x] for x in input_axes if x in mapping_dict]
        axes_to_map = [i for i, x in enumerate(input_axes) if x in mapping_dict]
        return np.moveaxis(array, axes_to_map, new_positions)

    @classmethod
    def reorder_axes(cls, array: npt.NDArray[ScalarT], axes: str) -> np.ndarray[ImageShape, np.dtype[ScalarT]]:
        """
        Reorder axes to internal storage format.

        :param np.ndarray array: array to have changed order of axes
        :param str axes: axes order
        :return: array with correct order of axes
        """
        return cls._reorder_axes(array, axes, cls.array_axis_order)

    def get_dimension_number(self) -> int:
        """Return number of nontrivial dimensions."""
        return np.squeeze(self._channel_arrays[0]).ndim

    def get_dimension_letters(self) -> str:
        """
        :return: letters which indicates non trivial dimensions
        """
        return "".join(
            key for val, key in zip(self._channel_arrays[0].shape, self.array_axis_order, strict=True) if val > 1
        )

    def substitute(
        self,
        data: _IMAGE_DATA | None = None,
        image_spacing: Sequence[float] | None = None,
        time_increment: float | None = None,
        file_path: str | Path | None = None,
        mask: MaskInput | None = _DEF,
        default_coloring: Sequence[ColorMap | None] | None = None,
        ranges: Sequence[tuple[float, float]] | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> typing.Self:
        """Create copy of image with substitution of not None elements."""
        data = self._channel_arrays if data is None else data
        image_spacing = self._image_spacing if image_spacing is None else image_spacing
        time_increment = self._time_increment if time_increment is None else time_increment
        file_path = self.file_path if file_path is None else file_path
        mask = self._mask_array if mask is _DEF else mask
        default_coloring = self.default_coloring if default_coloring is None else default_coloring
        ranges = self.ranges if ranges is None else ranges
        channel_names = self.channel_names if channel_names is None else channel_names

        channel_info = [
            ChannelInfo(name=name, color_map=color, contrast_limits=contrast_limits)
            for name, color, contrast_limits in zip_longest(channel_names, default_coloring, ranges)
        ]

        return self.__class__(
            data=data,
            spacing=image_spacing,
            time_increment=time_increment,
            file_path=file_path,
            mask=mask,
            axes_order=self.axis_order,
            channel_info=channel_info,
            metadata_dict=self.metadata,
        )

    def set_mask(self, mask: MaskInput | None, axes: str | None = None) -> None:
        """
        Set mask for image, check if it has proper shape.

        :param mask: mask in same shape like image. May not contains 1 dim axes.
        :param axes: order of axes in mask, use if different than :py:attr:`return_order`
        :raise ValueError: on wrong shape
        """
        if mask is None:
            self._mask_array = None
        elif axes is not None:
            self._mask_array = self.fit_mask_to_image(self.reorder_axes(mask, axes))
        else:
            self._mask_array = self.fit_mask_to_image(mask)

    def get_data(self) -> np.ndarray:
        if "C" in self.axis_order:
            return np.stack(self._channel_arrays, axis=self.axis_order.index("C"))
        return self._channel_arrays[0]

    @property
    def mask(self) -> MaskArray | None:
        return self._mask_array[:] if self._mask_array is not None else None

    @staticmethod
    def _fit_array_to_image(base_shape: Sequence[int], array: npt.NDArray[ScalarT]) -> npt.NDArray[ScalarT]:
        """Change shape of array with inserting single dimensional entries."""
        shape = list(array.shape)
        for i, el in enumerate(base_shape):
            if el == 1 and el != shape[i]:
                shape.insert(i, 1)
            elif el != shape[i]:
                raise ValueError(f"Wrong array shape {shape} for {base_shape}")
        if len(shape) != len(base_shape):
            raise ValueError(f"Wrong array shape {shape} for {base_shape}")
        return np.reshape(array, shape)

    def fit_array_to_image(self, array: npt.NDArray[ScalarT]) -> np.ndarray[ImageShape, np.dtype[ScalarT]]:
        """
        Change shape of array with inserting single dimensional entries.

        :param np.ndarray array: array to be fitted

        :return: reshaped array with added missing 1 in shape

        :raises ValueError: if cannot fit array
        """
        return self._fit_array_to_image(self._channel_arrays[0].shape, array)

    # noinspection DuplicatedCode
    def fit_mask_to_image(self, array: MaskInput) -> MaskArray:
        """
        Call :py:meth:`fit_array_to_image` and
        then relabel and change type to minimal
        which fit all information.
        """
        # boolean mask never reaches `reduce_array`, so mask is described here as an integer array
        mask = typing.cast("np.ndarray[ImageShape, np.dtype[np.integer]]", self.fit_array_to_image(array))
        if np.max(mask) == 1:
            return mask.astype(np.uint8)
        unique = np.unique(mask)
        if unique.size == 1:
            if unique[0] != 0:
                return np.ones(mask.shape, dtype=np.uint8)
            return mask.astype(np.uint8)
        max_val = np.max(unique)
        return reduce_array(mask, unique, max_val)

    def get_image_for_save(self) -> np.ndarray[TiffArrayShape, np.dtype[typing.Any]]:
        """
        :return: numpy array in imagej tiff order axes
        """
        if "C" in self.axis_order:
            return self._reorder_axes(
                np.stack(self._channel_arrays, axis=self.axis_order.index("C")), self.axis_order, "TZCYX"
            )
        return self._reorder_axes(self._channel_arrays[0], self.axis_order, "TZCYX")

    def get_mask_for_save(self) -> np.ndarray[TiffArrayShape, np.dtype[np.unsignedinteger]] | None:
        """
        :return: if image has mask then return mask with axes in proper order
        """
        if self._mask_array is None:
            return None
        return self._reorder_axes(self._mask_array, "".join(self.array_axis_order), "TZCYX")

    @property
    def has_mask(self) -> bool:
        """Check if image is masked."""
        return self._mask_array is not None

    @property
    def is_time(self) -> bool:
        """Check if image contains time data."""
        return self.times > 1

    @property
    def is_stack(self) -> bool:
        """Check if image contain 3d data."""
        return self.layers > 1

    @property
    def channels(self) -> int:
        """Number of image channels."""
        return len(self._channel_arrays)

    @property
    def layers(self) -> int:
        """z-dim of image."""
        return self._channel_arrays[0].shape[self.stack_pos]

    @property
    def times(self) -> int:
        """Number of time frames."""
        return self._channel_arrays[0].shape[self.time_pos]

    @property
    def plane_shape(self) -> tuple[int, int]:
        """y,x size of image."""
        return self._channel_arrays[0].shape[self.y_pos], self._channel_arrays[0].shape[self.x_pos]

    @property
    def shape(self) -> ImageShape:
        """Whole image shape. order of axes my change. Current order is in :py:attr:`return_order`."""
        return self._channel_arrays[0].shape

    def swap_time_and_stack(self) -> typing.Self:
        """
        Swap time and stack axes.
        For example my be used to convert time image in 3d image.
        """
        image_array_list = [np.swapaxes(x, self.time_pos, self.stack_pos) for x in self._channel_arrays]
        return self.substitute(data=self._image_data_normalize(image_array_list))

    @classmethod
    def get_axis_positions(cls) -> dict[str, int]:
        """
        :return: dict with mapping axis to its position
        :rtype: dict
        """
        return {letter: i for i, letter in enumerate(cls.axis_order)}

    @classmethod
    def get_array_axis_positions(cls) -> dict[str, int]:
        """
        :return: dict with mapping axis to its position for array fitted to image
        :rtype: dict
        """
        return {letter: i for i, letter in enumerate(cls.array_axis_order)}

    def get_data_by_axis(self, **kwargs: int | slice | str | Channel) -> np.ndarray:
        """
        Get part of data extracted by sub axis. Axis is selected by single letter from :py:attr:`axis_order`.

        :param kwargs: axis list with
        :return: selected part of image data
        """
        slices: list[int | slice] = [slice(None) for _ in range(len(self.array_axis_order))]
        axis_pos = self.get_array_axis_positions()
        if "c" in kwargs:
            kwargs["C"] = kwargs.pop("c")
        if "C" in kwargs:
            if isinstance(kwargs["C"], Channel):
                kwargs["C"] = kwargs["C"].value
            if isinstance(kwargs["C"], str):
                kwargs["C"] = self.channel_names.index(kwargs["C"])

        channel = kwargs.pop("C", slice(None) if "C" in self.axis_order else 0)
        if isinstance(channel, Channel):
            channel = channel.value

        axis_order = self.axis_order
        for name, value in kwargs.items():
            if name.upper() in axis_pos:
                slices[axis_pos[name.upper()]] = value  # type: ignore[assignment]
                if isinstance(value, int):
                    axis_order = axis_order.replace(name.upper(), "")

        slices_t = tuple(slices)
        if isinstance(channel, int):
            return self._channel_arrays[channel][slices_t]
        channel_arrays = self._channel_arrays[channel]  # type: ignore[index]
        return np.stack([x[slices_t] for x in channel_arrays], axis=axis_order.index("C"))

    def clip_array(self, array: npt.NDArray[ScalarT], **kwargs: int | slice) -> npt.NDArray[ScalarT]:
        """
        Clip array by axis. Axis is selected by single letter from :py:attr:`axis_order`.

        :param array: array to clip
        :param kwargs: mapping from axis to position or slice on this axis
        :return: clipped array
        """
        array = self.fit_array_to_image(array)
        slices: list[int | slice] = [slice(None) for _ in range(len(self.array_axis_order))]
        axis_pos = self.get_array_axis_positions()
        for name, value in kwargs.items():
            if (n := name.upper()) in axis_pos:
                slices[axis_pos[n]] = value
        return array[tuple(slices)]

    def get_channel(self, num: int | str | Channel) -> np.ndarray[ImageShape, np.dtype[typing.Any]]:
        """
        Alias for :py:func:`get_sub_data` with argument ``c=num``.

        :param int | str | Channel num: channel num or name to be extracted
        :return: given channel array
        :rtype: numpy.ndarray
        """
        return self.get_data_by_axis(c=num)

    def has_channel(self, num: int | str | Channel) -> bool:
        if isinstance(num, Channel):
            num = num.value

        if isinstance(num, str):
            return num in self.channel_names
        return 0 <= num < self.channels

    @deprecated("Image.get_layer is deprecated. Use get_data_by_axis instead")
    def get_layer(self, time: int, stack: int) -> np.ndarray:
        """
        Return single layer contains data for all channel.

        :param time: time coordinate. For images with not time use 0.
        :param stack: "z coordinate. For time data use 0.
        :return: data for given time and stack coordinate
        """
        return self.get_data_by_axis(T=time, Z=stack)

    @property
    def is_2d(self) -> bool:
        """
        Check if image z and time dimension are equal to 1.
        Equivalent to:
        `image.layers == 1 and image.times == 1`.
        """
        return self.layers == 1 and self.times == 1

    @property
    def spacing(self) -> Spacing:
        """Image spacing."""
        return tuple(self._image_spacing[1:]) if self.is_2d else self._image_spacing

    @property
    def time_increment(self) -> float:
        """Time spacing in seconds."""
        return self._time_increment

    @time_increment.setter
    def time_increment(self, value: float) -> None:
        """Set time spacing in seconds."""
        if value <= 0:
            raise ValueError("Time increment must be positive")
        self._time_increment = value

    def normalized_scaling(self, factor: float = DEFAULT_SCALE_FACTOR) -> Spacing:
        if self.is_2d:
            return (1, 1, *tuple(np.multiply(self.spacing, factor)))
        return (1, *tuple(np.multiply(self.spacing, factor)))

    @property
    def shift(self) -> Spacing:
        return self._shift[1:] if self.is_2d else self._shift

    @property
    def voxel_size(self) -> Spacing:
        """Alias for spacing."""
        return self.spacing

    def set_spacing(self, value: Sequence[float]) -> None:
        """Set image spacing."""
        if 0 in value:
            return
        if self.is_2d and len(value) + 1 == len(self._image_spacing):
            value = (1.0, *tuple(value))
        if len(value) != len(self._image_spacing):  # pragma: no cover
            raise ValueError("Correction of spacing fail.")
        self._image_spacing = tuple(value)

    @typing.overload
    @staticmethod
    def _frame_array(array: None, index_to_add: Iterable[int], frame: int = ...) -> None: ...

    @typing.overload
    @staticmethod
    def _frame_array(
        array: npt.NDArray[ScalarT], index_to_add: Iterable[int], frame: int = ...
    ) -> npt.NDArray[ScalarT]: ...

    @staticmethod
    def _frame_array(
        array: npt.NDArray[ScalarT] | None, index_to_add: Iterable[int], frame: int = FRAME_THICKNESS
    ) -> npt.NDArray[ScalarT] | None:
        if array is None:  # pragma: no cover
            return array
        result_shape = list(array.shape)
        image_pos = [slice(None) for _ in range(array.ndim)]

        for index in index_to_add:
            result_shape[index] += frame * 2
            image_pos[index] = slice(frame, result_shape[index] - frame)

        data = np.zeros(shape=result_shape, dtype=array.dtype)
        data[tuple(image_pos)] = array
        return data

    @staticmethod
    def calc_index_to_frame(array_axis: str, important_axis: str) -> list[int]:
        """
        Calculate in which axis frame should be added.

        :param str array_axis: list of image axis
        :param str important_axis: list of framed axis
        :return: list of indices to add frame.
        """
        return [array_axis.index(letter) for letter in important_axis]

    def _frame_cut_area(self, cut_area: Iterable[slice], frame: int) -> list[slice]:
        cut_area = list(cut_area)
        important_axis = "XY" if self.is_2d else "XYZ"
        for ind in self.calc_index_to_frame(self.array_axis_order, important_axis):
            sl = cut_area[ind]
            cut_area[ind] = slice(
                max(sl.start - frame, 0) if sl.start is not None else None,
                sl.stop + frame if sl.stop is not None else None,
                sl.step,
            )
        return cut_area

    def _cut_image_slices(self, cut_area: Iterable[slice], frame: int) -> tuple[list[np.ndarray], MaskArray | None]:
        new_mask = None
        cut_area = self._frame_cut_area(cut_area, frame)
        new_image = [x[tuple(cut_area)] for x in self._channel_arrays]
        if self._mask_array is not None:
            new_mask = self._mask_array[tuple(cut_area)]
        return new_image, new_mask

    def _roi_to_slices(self, roi: MaskInput) -> list[slice]:
        cut_area = self.fit_array_to_image(roi)
        points = np.nonzero(cut_area)
        lower_bound = np.min(points, axis=1)
        upper_bound = np.max(points, axis=1)
        return [slice(x, y + 1) for x, y in zip(lower_bound, upper_bound, strict=True)]

    def _cut_with_roi(
        self, cut_area: MaskInput, replace_mask: bool, frame: int
    ) -> tuple[list[np.ndarray], npt.NDArray[np.integer | np.bool_] | None]:
        new_mask = None
        cut_area = self.fit_array_to_image(cut_area)
        new_cut = tuple(self._roi_to_slices(cut_area))
        catted_cut_area = cut_area[new_cut]
        new_image = [np.copy(x[new_cut]) for x in self._channel_arrays]
        for el in new_image:
            el[catted_cut_area == 0] = 0
        if replace_mask:
            new_mask = catted_cut_area
        elif self._mask_array is not None:
            new_mask = self._mask_array[new_cut]
            new_mask[catted_cut_area == 0] = 0
        important_axis = "XY" if self.is_2d else "XYZ"
        new_image = [
            self._frame_array(x, self.calc_index_to_frame(self.array_axis_order, important_axis), frame)
            for x in new_image
        ]

        new_mask = self._frame_array(new_mask, self.calc_index_to_frame(self.array_axis_order, important_axis), frame)
        return new_image, new_mask

    def cut_image(
        self,
        cut_area: MaskInput | Iterable[slice],
        replace_mask: bool = False,
        frame: int = FRAME_THICKNESS,
        zero_out_cut_area: bool = True,
    ) -> typing.Self:
        """
        Create new image base on mask or list of slices.

        :param bool replace_mask: if cut area is represented by mask array,
        then in result image the mask is set base on cut_area if cur_area is np.ndarray
        :param typing.Union[np.ndarray, typing.Iterable[slice]] cut_area: area to cut. Defined with slices or mask
        :param int frame: additional frame around cut_area
        :param bool zero_out_cut_area: if data outside of cut_area should be set to zero.
            Used only if cut_area is np.ndarray
        :return: Image
        """
        if isinstance(cut_area, np.ndarray):
            if zero_out_cut_area:
                new_image, new_mask = self._cut_with_roi(cut_area, replace_mask, frame)
            else:
                new_cut = self._roi_to_slices(cut_area)
                new_image, new_mask = self._cut_image_slices(new_cut, frame)
                if replace_mask:
                    new_mask = cut_area[tuple(self._frame_cut_area(new_cut, frame))]
        else:
            new_image, new_mask = self._cut_image_slices(cut_area, frame)

        return self.__class__(
            data=self._image_data_normalize(new_image),
            spacing=self._image_spacing,
            file_path=None,
            mask=new_mask,
            channel_info=self._channel_info,
            axes_order=self.axis_order,
        )

    def get_imagej_colors(self) -> list[np.ndarray[tuple[typing.Literal[3], typing.Literal[256]], np.dtype[np.uint8]]]:
        """Get colors in format used by imagej.

        :return: list of 3x256 arrays with RGB values
        :rtype: list of numpy.ndarray
        """
        res = []
        for color in self.default_coloring:
            if isinstance(color, str):
                if color.startswith("#"):
                    color_array = _hex_to_rgb(color)
                else:
                    color_array = _name_to_rgb(color)
                res.append(np.array([np.linspace(0, x, num=256) for x in color_array]).astype(np.uint8))
            elif color.ndim == 1:
                res.append(np.array([np.linspace(0, x, num=256) for x in color]).astype(np.uint8))
            elif color.shape[-1] != 256:
                res.append(
                    np.array(
                        [
                            np.interp(np.linspace(0, 255, num=256), np.linspace(0, color.shape[-1], num=256), x)
                            for x in color
                        ]
                    )
                )
            else:
                res.append(color.astype(np.uint8))
        return res

    def get_ome_colors(self) -> list[int]:
        """Get colors in format used by OME, a single integer encoding RGB value.

        :returns: list of integers representing colors
        """
        res = []
        default_colors = ["red", "blue", "green", "yellow", "magenta", "cyan"]
        for i, color in enumerate(self.default_coloring):
            if isinstance(color, str):
                if color.startswith("#"):
                    color_array = _hex_to_rgb(color)
                else:
                    color_array = _name_to_rgb(color)
                res.append(_rgb_to_signed_int(color_array))
            elif color.ndim == 1:
                # treat as RGB
                res.append(_rgb_to_signed_int(tuple(color)[:3]))
            else:
                logging.warning(
                    "Do not support custom colormap in ome colors. Use %s", default_colors[i % len(default_colors)]
                )
                color_array = _name_to_rgb(default_colors[i % len(default_colors)])
                res.append(_rgb_to_signed_int(color_array))
        return res

    def get_colors(self) -> list[str | list[int]]:
        res: list[str | list[int]] = []
        for color in self.default_coloring:
            if isinstance(color, str):
                res.append(color)
            elif color.ndim == 2:
                res.append(list(color[:, -1]))
            else:
                res.append(list(color))
        return res

    def get_um_spacing(self) -> Spacing:
        """Image spacing in micrometers."""
        return tuple(float(x * 10**6) for x in self.spacing)

    def get_um_shift(self) -> Spacing:
        """Image spacing in micrometers."""
        return tuple(float(x * 10**6) for x in self.shift)

    def get_ranges(self) -> list[tuple[float, float]]:
        """Image brightness ranges for each channel."""
        return self.ranges[:]

    def __str__(self) -> str:
        return (
            f"{self.__class__} Shape {self._channel_arrays[0].shape}, dtype: {self._channel_arrays[0].dtype}, "
            f"labels: {self.channel_names}, coloring: {self.get_colors()} mask: {self.has_mask}"
        )

    def __repr__(self) -> str:
        mask = self.mask
        mask_info = f"mask=True, mask_dtype={mask.dtype}" if mask is not None else "mask=False"
        return (
            f"Image(shape={self._channel_arrays[0].shape} dtype={self._channel_arrays[0].dtype}, spacing={self.spacing}"
            f", labels={self.channel_names}, channels={self.channels}, axes={self.axis_order!r}, {mask_info})"
        )

    @classmethod
    def _image_data_normalize(cls, data: _IMAGE_DATA) -> _IMAGE_DATA:
        if isinstance(data, np.ndarray):
            return data
        if cls.axis_order.startswith("C"):
            shape = data[0].shape
            if any(x.shape != shape for x in data):
                raise ValueError(f"Shape of arrays are different {[x.shape for x in data]}")
            return data
        if "C" not in cls.axis_order:
            return data[0]
        return np.stack(data, axis=cls.axis_order.index("C"))


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    """
    Convert a hex color code to an RGB tuple.

    :param str hex_code: The hex color code, either short form (#RGB) or long form (#RRGGBB)
    :return: A tuple containing the RGB values (R, G, B)
    """
    hex_code = hex_code.lstrip("#")

    if len(hex_code) in {3, 4}:
        hex_code = "".join([c * 2 for c in hex_code])
    elif len(hex_code) not in {6, 8}:
        raise ValueError(f"Invalid hex code format: {hex_code}")

    return int(hex_code[:2], 16), int(hex_code[2:4], 16), int(hex_code[4:6], 16)


def _name_to_rgb(name: str) -> tuple[int, int, int]:
    """
    Convert a color name to an RGB tuple.

    :param str name: The color name
    :return: A tuple containing the RGB values (R, G, B)
    """
    name = name.lower()
    if name not in _NAMED_COLORS:
        raise ValueError(f"Unknown color name: {name}")
    return _hex_to_rgb(_NAMED_COLORS[name])


def _rgb_to_signed_int(rgb: tuple[int, int, int]) -> int:
    """Convert an RGB tuple to a signed integer representation."""
    r, g, b = (np.int32(x) for x in rgb[:3])
    return np.int32((r << 24) | (g << 16) | (b << 8) | np.int32(255))


try:
    from vispy.color import get_color_dict
except ImportError:  # pragma: no cover
    _NAMED_COLORS = {
        "red": "#FF0000",
        "green": "#008000",
        "blue": "#0000FF",
        "yellow": "#FFFF00",
        "cyan": "#00FFFF",
        "magenta": "#FF00FF",
        "white": "#FFFFFF",
        "black": "#000000",
        "orange": "#FFA500",
    }
else:
    _NAMED_COLORS = get_color_dict()
