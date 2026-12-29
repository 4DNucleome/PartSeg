import typing

from pydantic import BaseModel as PydanticBaseModel

from PartSegCore.algorithm_describe_base import AlgorithmProperty
from PartSegCore.image_transforming.transform_base import TransformBase
from PartSegCore.roi_info import ROIInfo
from PartSegImage import Image


class SwapTimeStack(TransformBase):
    @classmethod
    def transform(
        cls,
        image: Image,
        roi_info: ROIInfo,
        arguments: dict[str, typing.Any],
        callback_function: typing.Callable[[str, int], None] | None = None,
    ) -> tuple[Image, ROIInfo | None]:
        return image.swap_time_and_stack(), None

    @classmethod
    def get_fields_per_dimension(cls, image: Image) -> list[str | AlgorithmProperty]:
        return cls.get_fields()

    @classmethod
    def calculate_initial(cls, image: Image) -> dict[str, typing.Any] | PydanticBaseModel:
        return cls.get_default_values()

    @classmethod
    def get_name(cls) -> str:
        return "Swap time and Z dim"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return []
