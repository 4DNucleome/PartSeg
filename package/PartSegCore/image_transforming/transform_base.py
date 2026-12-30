from abc import ABC
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel as PydanticBaseModel

from PartSegCore.algorithm_describe_base import AlgorithmDescribeBase, AlgorithmProperty
from PartSegCore.roi_info import ROIInfo
from PartSegImage import Image


class TransformBase(AlgorithmDescribeBase, ABC):
    @classmethod
    def transform(
        cls,
        image: Image,
        roi_info: ROIInfo,
        arguments: dict[str, Any],
        callback_function: Callable[[str, int], None] | None = None,
    ) -> tuple[Image, ROIInfo | None]:
        raise NotImplementedError

    @classmethod
    def get_fields_per_dimension(cls, image: Image) -> list[str | AlgorithmProperty] | type[PydanticBaseModel]:
        raise NotImplementedError

    @classmethod
    def calculate_initial(cls, image: Image) -> dict[str, Any] | PydanticBaseModel:
        raise NotImplementedError
