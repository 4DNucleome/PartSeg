from __future__ import annotations

import copy
import inspect
import itertools
import traceback
import typing
import warnings
import weakref
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import suppress
from traceback import StackSummary

import numpy as np
from local_migrator import register_class
from psygnal import Signal
from pydantic import BaseModel as PydanticBaseModel
from sentry_sdk.utils import safe_repr as _safe_repr
from typing_extensions import deprecated

ErrorInfo = tuple[Exception, StackSummary | tuple[dict[str, typing.Any], StackSummary]]

CallbackT = typing.TypeVar("CallbackT", bound=typing.Callable[..., typing.Any])


__author__ = "Grzegorz Bokota"

if typing.TYPE_CHECKING:
    from types import MethodType

    from napari.layers import Image


def bisect(
    arr: typing.Sequence[typing.Any] | np.ndarray,
    val: typing.Any,
    comp: typing.Callable[[typing.Any, typing.Any], bool],
) -> int:
    left = -1
    right = len(arr)
    while right - left > 1:
        mid = (left + right) >> 1
        if comp(arr[mid], val):
            left = mid
        else:
            right = mid
    return right


def numpy_repr(val: np.ndarray | None) -> str:
    if val is None:  # pragma: no cover
        return repr(val)
    if val.size < 20:
        return repr(val)
    return f"array(size={val.size}, shape={val.shape}, dtype={val.dtype}, min={val.min()}, max={val.max()})"


class CallbackBase(ABC):
    @abstractmethod
    def is_alive(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def __call__(self, *args: typing.Any, **kwarg: typing.Any) -> None:
        raise NotImplementedError


class CallbackFun(CallbackBase):
    def __init__(self, fun: typing.Callable[..., typing.Any], max_args: int | None = None) -> None:
        self.fun = fun
        self.count = _inspect_signature(fun) if max_args is None else max_args

    def is_alive(self) -> bool:
        return True

    def __call__(self, *args: typing.Any, **kwarg: typing.Any) -> None:
        self.fun(*args[: self.count], **kwarg)


class CallbackMethod(CallbackBase):
    def __init__(self, method: MethodType, max_args: int | None = None) -> None:
        obj, name = self._get_proper_name(method)
        self.ref = weakref.ref(obj)
        self.name = name
        self.count = _inspect_signature(method) if max_args is None else max_args

    @staticmethod
    def _get_proper_name(callback: MethodType) -> tuple[typing.Any, str]:
        obj = callback.__self__
        if not hasattr(obj, callback.__name__) or getattr(obj, callback.__name__) != callback:
            # some decorators will alter method.__name__, so that obj.method
            # will not be equal to getattr(obj, obj.method.__name__). We check
            # for that case here and traverse to find the right method here.
            for name in dir(obj):
                meth = getattr(obj, name)
                if inspect.ismethod(meth) and meth == callback:
                    return obj, name
            raise RuntimeError(f"During bind method {callback} of object {obj} an error happen")
        return obj, callback.__name__

    def is_alive(self) -> bool:
        return self.ref() is not None

    def __call__(self, *args: typing.Any, **kwarg: typing.Any) -> None:
        obj = self.ref()
        if obj is not None:
            getattr(obj, self.name)(*args[: self.count], **kwarg)


def _inspect_signature(slot: typing.Callable[..., typing.Any]) -> int | None:
    """
    Count maximal number of positional argument.

    :param slot: callable to be checked
    :return: number of parameters which could be passed to callable, None if unbound
    """
    if hasattr(slot, "__module__") and isinstance(slot.__module__, str) and slot.__module__.startswith("superqt"):
        return 0
    try:
        signature = inspect.signature(slot)
    except ValueError:
        return 0
    count = 0
    for parameter in signature.parameters.values():
        if parameter.kind in [inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD]:
            count += 1
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            count = None
            break
    return count


def get_callback(callback: typing.Callable[..., typing.Any] | MethodType, max_args: int | None = None) -> CallbackBase:
    if inspect.ismethod(callback):
        return CallbackMethod(callback, max_args)

    return CallbackFun(callback, max_args)


@register_class(old_paths=["PartSegCore.json_hooks.EventedDict"], allow_errors_in_values=True)
class EventedDict(typing.MutableMapping[str, typing.Any]):
    """
    Class for storing data in dictionary with possibility to connect to change of data.

    :param klass: class of stored data. It could be Type or dict with key as name of key and value as class of data.
        Key "*" is used as default class, for key different form specified one. .
    :param kwargs: initial content of dictionary
    """

    setted = Signal(str)
    deleted = Signal(str)

    def __deepcopy__(self, memodict: dict[int, typing.Any] | None = None) -> typing.Self:
        if memodict is None:
            memodict = {}
        cls = self.__class__
        result = cls(self._klass, **copy.deepcopy(self._dict))
        result.base_key = self.base_key
        memodict[id(self)] = result
        return result

    def __init__(self, klass: type | dict[str, typing.Any] | None = None, /, **kwargs: typing.Any) -> None:
        super().__init__()
        self._dict: dict[str, typing.Any] = {}
        if klass is None:
            klass = object
        self._klass: dict[str, typing.Any] = klass if isinstance(klass, dict) else {"*": klass}

        for key, dkt in kwargs.items():
            self[key] = dkt
        self.base_key = ""

    def __setitem__(self, k: str, v: typing.Any) -> None:
        klass = self._klass.get(k, self._klass.get("*", object))
        if isinstance(klass, dict):
            if not isinstance(v, typing.MutableMapping):
                raise TypeError(f"Value for key {k} should be dict")
        elif not isinstance(v, klass):
            raise TypeError(f"Value {v} for key {k} is not instance of {klass}")

        if isinstance(v, dict):
            v = EventedDict(klass, **v)
        if isinstance(v, EventedDict):
            v.base_key = k
            v._klass = klass if isinstance(klass, dict) else {"*": klass}
            v.setted.connect(self._propagate_setitem)
            v.deleted.connect(self._propagate_del)
        if k in self._dict and isinstance(self._dict[k], EventedDict):
            self._dict[k].setted.disconnect(self._propagate_setitem)
            self._dict[k].deleted.disconnect(self._propagate_del)
        old_value = self._dict.get(k)
        with suppress(ValueError):
            if old_value == v:
                return
        self._dict[k] = v
        self.setted.emit(k)

    def __delitem__(self, k: str) -> None:
        if k in self._dict and isinstance(self._dict[k], EventedDict):
            self._dict[k].setted.disconnect(self._propagate_setitem)
            self._dict[k].deleted.disconnect(self._propagate_del)
        del self._dict[k]
        self.deleted.emit(k)

    def __getitem__(self, k: str) -> typing.Any:
        return self._dict[k]

    def __len__(self) -> int:
        return len(self._dict)

    def __iter__(self) -> typing.Iterator[str]:
        return iter(self._dict)

    def as_dict(self) -> dict[str, typing.Any]:
        return copy.copy(self._dict)

    def as_dict_deep(self) -> dict[str, typing.Any]:
        return {k: v.as_dict_deep() if isinstance(v, EventedDict) else v for k, v in self._dict.items()}

    def __str__(self) -> str:
        return f"EventedDict[{self._klass}]({self._dict})"

    def __repr__(self) -> str:
        return f"EventedDict(klass={self._klass}, {self._dict!r})"

    def _propagate_setitem(self, key: str) -> None:
        # Fixme when partial disconnect will work
        sender: EventedDict = Signal.sender()
        if sender.base_key:
            self.setted.emit(f"{sender.base_key}.{key}")
        else:
            self.setted.emit(key)

    def _propagate_del(self, key: str) -> None:
        # Fixme when partial disconnect will work
        sender: EventedDict = Signal.sender()
        if sender.base_key:
            self.deleted.emit(f"{sender.base_key}.{key}")
        else:
            self.deleted.emit(key)


def recursive_update_dict(
    main_dict: typing.MutableMapping[str, typing.Any], other_dict: typing.Mapping[str, typing.Any]
) -> None:
    """
    Recursive update main_dict with elements of other_dict.

    :param main_dict: dict to be updated recursively
    :param other_dict: source dict

    >>> dkt1 = {"test": {"test": 1, "test2": {"test4": 1}}}
    >>> dkt2 = {"test": {"test": 4, "test2": {"test2": 1}}}
    >>> recursive_update_dict(dkt1, dkt2)
    >>> dkt1
        {"test": {"test": 1, "test2": {"test4": 1, "test2": 1}}}
    """
    for key, val in other_dict.items():
        if (
            key in main_dict
            and isinstance(main_dict[key], typing.MutableMapping)
            and isinstance(val, typing.MutableMapping)
        ):
            recursive_update_dict(main_dict[key], val)
        else:
            main_dict[key] = val


@register_class(old_paths=["PartSegCore.json_hooks.ProfileDict"], allow_errors_in_values=True)
class ProfileDict:
    """
    Dict for storing recursive data. The path is dot separated.

    :param klass: class of stored data. Same as in :py:class:`EventedDict`
    :param kwargs: initial data

    >>> dkt = ProfileDict()
    >>> dkt.set(["aa", "bb", "c1"], 7)
    >>> dkt.get(["aa", "bb", "c1"])
        7
    >>> dkt.get("aa.bb.c2", 8)
        8
    >>> dkt.get("aa.bb")
        {'c1': 7, 'c2': 8}
    """

    def __init__(self, klass: type | dict[str, typing.Any] | None = None, **kwargs: typing.Any) -> None:
        self._my_dict = EventedDict(klass, **kwargs)
        self._callback_dict: dict[str, list[CallbackBase]] = defaultdict(list)

        self._my_dict.setted.connect(self._call_callback)
        self._my_dict.deleted.connect(self._call_callback)

    def as_dict(self) -> dict[str, typing.Any]:
        return self.my_dict.as_dict()

    @property
    def my_dict(self) -> EventedDict:
        return self._my_dict

    @my_dict.setter
    def my_dict(self, value: dict[str, typing.Any] | EventedDict) -> None:
        if isinstance(value, dict):
            value = EventedDict(**value)

        self._my_dict.setted.disconnect(self._call_callback)
        self._my_dict.deleted.disconnect(self._call_callback)
        self._my_dict = value
        self._my_dict.setted.connect(self._call_callback)
        self._my_dict.deleted.connect(self._call_callback)

    def update(self, ob: ProfileDict | dict[str, typing.Any] | None = None, **kwargs: typing.Any) -> None:
        """
        Update dict recursively. Use :py:func:`~.recursive_update_dict`.

        :param ob: data source
        :param kwargs: data source, as keywords
        """
        if isinstance(ob, ProfileDict):
            recursive_update_dict(self.my_dict, ob.my_dict)
            recursive_update_dict(self.my_dict, kwargs)
        elif isinstance(ob, dict):
            recursive_update_dict(self.my_dict, ob)
            recursive_update_dict(self.my_dict, kwargs)
        elif ob is None:
            recursive_update_dict(self.my_dict, kwargs)

    def profile_change(self) -> None:
        for callback in itertools.chain(*self._callback_dict.values()):
            callback()

    def connect(
        self, key_path: typing.Sequence[str] | str, callback: CallbackT, maxargs: int | None = None
    ) -> CallbackT:
        """
        Connect function to receive information when object on path was changed using :py:meth:`.set`.

        :param key_path: path for which signal should be emitted
        :param callback: parameterless function which should be called
        :param maxargs: maximum number of positional arguments passed to callback.
            If None then it is determined from callback signature. It falls back to 0
            for `superqt` callables and callables whose signature cannot be inspected.

        :return: callback function itself.
        """
        if not isinstance(key_path, str):
            key_path = ".".join(key_path)

        self._callback_dict[key_path].append(get_callback(callback, maxargs))
        return callback

    def set(self, key_path: typing.Sequence[str] | str, value: typing.Any) -> typing.Any:
        """
        Set value from dict.

        :param key_path: Path to element. If is string then will be split on '.' (`key_path.split('.')`)
        :param value: Value to set.
        :return: stored value. If `value` is dict then it is converted to :py:class:`EventedDict`
        """
        if isinstance(key_path, str):
            key_path = key_path.split(".")
        curr_dict = self.my_dict
        i = 0
        try:
            for i, key in enumerate(key_path[:-1]):  # noqa: B007
                # TODO add check if next step element is dict and create custom information
                curr_dict = curr_dict[key]
        except KeyError:
            for key2 in key_path[i:-1]:
                with curr_dict.setted.blocked():
                    curr_dict[key2] = {}
                curr_dict = curr_dict[key2]
        if isinstance(value, dict):
            value = EventedDict(**value)
        curr_dict[key_path[-1]] = value
        return curr_dict[key_path[-1]]

    def _call_callback(self, key_path: typing.Sequence[str] | str) -> None:
        if isinstance(key_path, str):
            key_path = key_path.split(".")
        full_path = ".".join(key_path[1:])
        callback_path = ""
        callback_list = []
        if callback_path in self._callback_dict:
            callback_list = self._callback_dict[callback_path]

        for callback_path in itertools.accumulate(key_path[1:], lambda x, y: f"{x}.{y}"):
            if callback_path in self._callback_dict:
                li = self._callback_dict[callback_path]
                li = [x for x in li if x.is_alive()]
                self._callback_dict[callback_path] = li
                callback_list.extend(li)
        for callback in callback_list:
            callback(full_path)

    def get(self, key_path: typing.Sequence[str] | str, default: typing.Any = None) -> typing.Any:
        """
        Get value from dict.

        :param key_path: Path to element. If is string then will be split on . (`key_path.split('.')`).
        :param default: default value if element missed in dict.
        :raise KeyError: on missed element if default is not provided.
        :return: requested value
        """
        if isinstance(key_path, str):
            key_path = key_path.split(".")
        curr_dict = self.my_dict
        try:
            for key in key_path:
                curr_dict = curr_dict[key]
        except KeyError as e:
            if default is None:
                raise e

            val = copy.deepcopy(default)
            return self.set(key_path, val)

        return curr_dict

    def verify_data(self) -> bool:
        """
        Call :py:func:`~.check_loaded_dict` on inner structures.
        """
        return check_loaded_dict(self.my_dict)

    @deprecated("Deprecated, use pop errors instead", category=FutureWarning)
    def filter_data(self) -> None:  # pragma: no cover
        self.pop_errors()

    def pop_errors(self) -> list[tuple[str, typing.MutableMapping[str, typing.Any]]]:
        """Remove problematic entries from dict."""
        error_list = []
        for group, up_dkt in list(self.my_dict.items()):
            if not isinstance(up_dkt, (dict, EventedDict)):
                continue
            error_list.extend(
                (f"{group}.{key}", up_dkt.pop(key)) for key, dkt in list(up_dkt.items()) if not check_loaded_dict(dkt)
            )

        return error_list


def check_loaded_dict(dkt: typing.Any) -> bool:
    """
    Recursive check if dict `dkt` or any sub dict contains '__error__' key.

    :param dkt: dict to check
    :return: False if '__error__' key is found, True otherwise
    """
    if not isinstance(dkt, (dict, EventedDict)):
        return True
    if "__error__" in dkt:
        return False
    return all(check_loaded_dict(val) for val in dkt.values())


class BaseModel(PydanticBaseModel):
    class Config:
        extra = "forbid"

    def __getitem__(self, item: str) -> typing.Any:
        if item in self.__class__.model_fields:
            warnings.warn("Access to attribute by [] is deprecated. Use . instead", FutureWarning, stacklevel=2)
            return getattr(self, item)
        raise KeyError(f"{item} not found in {self.__class__.__name__}")

    def model_copy(self: typing.Self, *, validate: bool = True, **kwargs: typing.Any) -> typing.Self:
        copy_res = super().model_copy(**kwargs)
        if validate:
            return self.__class__(**{name: getattr(copy_res, name) for name in copy_res.model_fields_set})
        return copy_res

    def copy(self: typing.Self, *, validate: bool = True, **kwargs: typing.Any) -> typing.Self:
        copy_res = super().copy(**kwargs)
        if validate:
            return self.validate(
                dict(
                    copy_res._iter(  # pylint: disable=protected-access
                        to_dict=False, by_alias=False, exclude_unset=True
                    )
                )
            )
        return copy_res


def iterate_names(base_name: str, data_dict: typing.Container[str], max_length: int | None = None) -> str | None:
    if base_name not in data_dict:
        return base_name[:max_length]
    if max_length is not None:
        max_length -= 5
    for i in range(1, 100):
        res_name = f"{base_name[:max_length]} ({i})"
        if res_name not in data_dict:
            return res_name
    return None


def napari_image_repr(image: Image) -> str:
    return (
        f"<Image of shape: {image.data.shape}, dtype: {image.data.dtype}, "
        f"slice {getattr(image, '_slice_indices', None)}>"
    )


def safe_repr(val: typing.Any) -> str:
    from napari.layers import Image  # noqa: PLC0415

    if isinstance(val, np.ndarray):
        return numpy_repr(val)
    if isinstance(val, Image):
        return napari_image_repr(val)
    return _safe_repr(val)


def pre_prepare_traceback_for_queue(exc: BaseException) -> StackSummary:
    """
    Prepare exception for sending it through the multiprocessing queue.

    :param exc: exception to prepare
    :return: prepared exception
    """
    traceback_list = traceback.extract_tb(exc.__traceback__)
    for el in traceback_list:
        if hasattr(el, "_code"):
            del el._code
    return traceback_list


def prepare_error_data(exception: Exception) -> ErrorInfo:
    try:
        from sentry_sdk.serializer import serialize  # noqa: PLC0415
        from sentry_sdk.utils import event_from_exception  # noqa: PLC0415

        event = event_from_exception(exception)[0]
        event = serialize(event)
        return exception, (event, pre_prepare_traceback_for_queue(exception))
    except ImportError:  # pragma: no cover
        return exception, pre_prepare_traceback_for_queue(exception)
