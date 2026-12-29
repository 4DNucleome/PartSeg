import json
import os.path
import tarfile
import typing
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
import tifffile
from numpy import typing as npt

from PartSegCore.algorithm_describe_base import AlgorithmProperty, Register
from PartSegCore.analysis.io_utils import ProjectTuple, project_version_info
from PartSegCore.io_utils import NotSupportedImage, SaveBase, SaveMaskAsTiff, SaveROIAsNumpy, SaveROIAsTIFF, get_tarinfo
from PartSegCore.json_hooks import PartSegEncoder
from PartSegCore.project_info import HistoryElement
from PartSegCore.roi_info import ROIInfo
from PartSegCore.universal_const import UNIT_SCALE, Units
from PartSegImage import Channel, Image, ImageWriter

__all__ = [
    "SaveAsNumpy",
    "SaveAsTiff",
    "SaveCmap",
    "SaveProfilesToJSON",
    "SaveProject",
    "SaveXYZ",
    "save_dict",
]


# TODO add progress function to io
def save_project(
    file_path: str | Path,
    image: Image,
    roi_info: ROIInfo,
    mask: npt.NDArray[np.integer | np.bool_] | None,
    history: typing.Iterable[HistoryElement],
    algorithm_parameters: dict[str, typing.Any],
) -> None:
    # TODO add support for binary objects
    ext = os.path.splitext(file_path)[1]
    tar_mod = "w:bz2" if ext.lower() in [".bz2", ".tbz2"] else "w:gz"
    with tarfile.open(file_path, tar_mod) as tar:
        segmentation_buff = BytesIO()
        # noinspection PyTypeChecker
        tifffile.imwrite(segmentation_buff, roi_info.roi)
        segmentation_tar = get_tarinfo("segmentation.tif", segmentation_buff)
        tar.addfile(segmentation_tar, fileobj=segmentation_buff)
        if roi_info.alternative:
            alternative_buff = BytesIO()
            np.savez(alternative_buff, **roi_info.alternative)
            alternative_tar = get_tarinfo("alternative.npz", alternative_buff)
            tar.addfile(alternative_tar, fileobj=alternative_buff)
        if mask is not None:
            if mask.dtype == bool:
                mask = mask.astype(np.uint8)
            segmentation_buff = BytesIO()
            # noinspection PyTypeChecker
            tifffile.imwrite(segmentation_buff, mask)
            segmentation_tar = get_tarinfo("mask.tif", segmentation_buff)
            tar.addfile(segmentation_tar, fileobj=segmentation_buff)
        image_buff = BytesIO()
        ImageWriter.save(image, image_buff, compression=None)
        tar_image = get_tarinfo("image.tif", image_buff)
        tar.addfile(tarinfo=tar_image, fileobj=image_buff)
        para_str = json.dumps(algorithm_parameters, cls=PartSegEncoder)
        parameters_buff = BytesIO(para_str.encode("utf-8"))
        tar_algorithm = get_tarinfo("algorithm.json", parameters_buff)
        tar.addfile(tar_algorithm, parameters_buff)
        meta_str = json.dumps(
            {"project_version_info": str(project_version_info), "roi_annotations": roi_info.annotations},
            cls=PartSegEncoder,
        )
        meta_buff = BytesIO(meta_str.encode("utf-8"))
        tar_meta = get_tarinfo("metadata.json", meta_buff)
        tar.addfile(tar_meta, meta_buff)
        el_info = []
        for i, el in enumerate(history):
            el_info.append(
                {
                    "index": i,
                    "algorithm_name": el.roi_extraction_parameters["algorithm_name"],
                    "values": el.roi_extraction_parameters["values"],
                    "mask_property": el.mask_property,
                    "annotations": el.annotations,
                }
            )
            el.arrays.seek(0)
            hist_info = get_tarinfo(f"history/arrays_{i}.npz", el.arrays)
            el.arrays.seek(0)
            tar.addfile(hist_info, el.arrays)
        if el_info:
            hist_str = json.dumps(el_info, cls=PartSegEncoder)
            hist_buff = BytesIO(hist_str.encode("utf-8"))
            tar_algorithm = get_tarinfo("history/history.json", hist_buff)
            tar.addfile(tar_algorithm, hist_buff)


def _save_cmap(
    cmap_file: h5py.File,
    data: np.ndarray[tuple[int, int, int], np.dtype[np.number]],
    spacing: typing.Sequence[float],
    segmentation: np.ndarray[tuple[int, int, int], np.dtype[np.integer]],
    reverse_base: float,
    cmap_profile: typing.Mapping[str, typing.Any],
    metadata: typing.Mapping[str, typing.Any] | None = None,
) -> h5py.File:
    if cmap_profile["reverse"]:
        data = reverse_base - data
        data[data < 0] = 0
    data = np.copy(data)
    data[segmentation == 0] = 0
    grp = cmap_file.create_group("Chimera/image1")
    z, y, x = data.shape
    data_set = grp.create_dataset("data_zyx", (z, y, x), dtype="f", compression="gzip")
    data_set[...] = data

    if metadata:
        meta_group = cmap_file.create_group("Chimera/image1/Statistics")
        for key, val in metadata.items():
            meta_group.attrs[key] = val

    grp = cmap_file["Chimera"]
    grp.attrs["CLASS"] = np.bytes_("GROUP")
    grp.attrs["TITLE"] = np.bytes_("")
    grp.attrs["VERSION"] = np.bytes_("1.0")

    grp = cmap_file["Chimera/image1"]
    grp.attrs["CLASS"] = np.bytes_("GROUP")
    grp.attrs["TITLE"] = np.bytes_("")
    grp.attrs["VERSION"] = np.bytes_("1.0")
    grp.attrs["step"] = np.array(spacing, dtype=np.float32)[::-1] * UNIT_SCALE[cmap_profile["units"].value]

    return cmap_file


def save_cmap(
    file: str | Path | h5py.File | BytesIO,
    data: np.ndarray[tuple[int, int, int], np.dtype[np.number]],
    spacing: typing.Sequence[float],
    segmentation: np.ndarray[tuple[int, int, int], np.dtype[np.integer]],
    reverse_base: float,
    cmap_profile: typing.Mapping[str, typing.Any],
    metadata: typing.Mapping[str, typing.Any] | None = None,
) -> None:
    if segmentation is None or np.max(segmentation) == 0:
        raise ValueError("No segmentation")
    if isinstance(file, (str, BytesIO, Path)):
        if isinstance(file, str) and os.path.exists(file):
            os.remove(file)
        with h5py.File(file, "w") as cmap_file:
            _save_cmap(cmap_file, data, spacing, segmentation, reverse_base, cmap_profile, metadata)
    elif isinstance(file, h5py.File):
        _save_cmap(file, data, spacing, segmentation, reverse_base, cmap_profile, metadata)
    else:
        raise ValueError(f"Wrong type of file argument, type: {type(file)}")


class SaveProject(SaveBase):
    @classmethod
    def get_name(cls) -> str:
        return "Project (*.tgz *.tbz2 *.gz *.bz2)"

    @classmethod
    def get_short_name(cls) -> str:
        return "project"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return []

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: ProjectTuple,
        parameters: dict[str, typing.Any] | None = None,
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        save_project(
            save_location,
            project_info.image,
            project_info.roi_info,
            project_info.mask,
            project_info.history,
            project_info.algorithm_parameters,
        )


class SaveCmap(SaveBase):
    @classmethod
    def get_name(cls) -> str:
        return "Chimera CMAP (*.cmap)"

    @classmethod
    def get_short_name(cls) -> str:
        return "cmap"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return [
            AlgorithmProperty("channel", "Channel", 0, value_type=Channel),
            AlgorithmProperty("separated_objects", "Separate Objects", False),
            AlgorithmProperty("clip", "Clip area", False),
            AlgorithmProperty("units", "Units", Units.nm, value_type=Units),
            AlgorithmProperty(
                "reverse", "Reverse", False, help_text="Reverse brightness off image (for electron microscopy)"
            ),
        ]

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: ProjectTuple,
        parameters: dict[str, typing.Any],
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        if project_info.image.shape[project_info.image.time_pos] != 1:
            raise NotSupportedImage("This save method o not support time data")
        data = project_info.image.get_data_by_axis(c=parameters["channel"], t=0)
        spacing = project_info.image.spacing
        segmentation = project_info.image.clip_array(project_info.roi_info.roi, t=0)

        reverse_base = float(np.mean(data[segmentation == 0]))
        if parameters.get("clip", False):
            positions = np.transpose(np.nonzero(segmentation))
            clip_down = np.min(positions, 0)
            clip_up = np.max(positions, 0)
            clip = tuple(slice(x, y + 1) for x, y in zip(clip_down, clip_up, strict=True))
            data = data[clip]
            segmentation = segmentation[clip]

        if parameters["separated_objects"] and isinstance(save_location, (str, Path)):
            for i in range(1, np.max(segmentation) + 1):
                seg = (segmentation == i).astype(np.uint8)
                if np.any(seg):
                    base, ext = os.path.splitext(save_location)
                    save_loc = f"{base}_comp{i}{ext}"
                    save_cmap(save_loc, data, spacing, seg, reverse_base, parameters)
        else:
            save_cmap(save_location, data, spacing, segmentation, reverse_base, parameters)


class SaveXYZ(SaveBase):
    @classmethod
    def get_name(cls) -> str:
        return "XYZ text (*.xyz *.txt)"

    @classmethod
    def get_short_name(cls) -> str:
        return "xyz"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return [
            AlgorithmProperty("channel", "Channel", 0, value_type=Channel),
            AlgorithmProperty("separated_objects", "Separate Objects", False),
            AlgorithmProperty("clip", "Clip area", False),
        ]

    @classmethod
    def _save(
        cls,
        save_location: str | BytesIO | Path,
        channel_image: npt.NDArray[np.number],
        segmentation_mask: npt.NDArray[np.bool_],
        shift: np.ndarray[tuple[int], np.dtype[np.integer]],
    ) -> None:
        positions = np.transpose(np.nonzero(segmentation_mask))
        positions = np.flip(positions, 1)
        positions -= shift
        values = channel_image[segmentation_mask]
        values = values.reshape(values.size, 1)
        data = np.append(positions, values, axis=1)
        fm = "%d" if np.issubdtype(channel_image.dtype, np.integer) else "%f"
        # noinspection PyTypeChecker
        np.savetxt(save_location, data, fmt=["%d"] * channel_image.ndim + [fm], delimiter=" ")

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: ProjectTuple,
        parameters: dict[str, typing.Any],
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        if project_info.roi_info.roi is None:
            raise ValueError("Not segmentation")
        if isinstance(save_location, (str, Path)) and not os.path.exists(os.path.dirname(save_location)):
            os.makedirs(os.path.dirname(save_location))
        if parameters.get("separated_objects", False) and not isinstance(save_location, (str, Path)):
            raise ValueError("Saving components to buffer not supported")
        if project_info.image.shape[project_info.image.time_pos] != 1 and "time" not in parameters:
            raise NotSupportedImage("This save method o not support time data")
        channel_image = project_info.image.get_data_by_axis(c=parameters["channel"], t=parameters.get("time", 0))

        segmentation_mask = np.array(project_info.roi_info.roi > 0)
        segmentation_mask = project_info.image.clip_array(segmentation_mask, t=parameters.get("time", 0))
        if parameters.get("clip", False):
            positions = np.transpose(np.nonzero(segmentation_mask))
            positions = np.flip(positions, 1)
            shift = np.min(positions, 0)
        else:
            shift = np.array([0] * segmentation_mask.ndim)
        cls._save(save_location, channel_image, segmentation_mask, shift)
        if parameters.get("separated_objects", False):
            components_count = np.bincount(project_info.roi_info.roi.flat)
            for i, size in enumerate(components_count[1:], 1):
                if size > 0:
                    segmentation_mask = np.array(project_info.roi_info.roi == i)[parameters.get("time", 0)]
                    base_path, ext = os.path.splitext(save_location)
                    new_save_location = f"{base_path}_part{i}{ext}"
                    cls._save(new_save_location, channel_image, segmentation_mask, shift)


class SaveAsTiff(SaveBase):
    @classmethod
    def get_name(cls) -> str:
        return "Image (*.tiff *.tif)"

    @classmethod
    def get_short_name(cls) -> str:
        return "tiff"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return []

    @classmethod
    def need_segmentation(cls) -> bool:
        return False

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: ProjectTuple,
        parameters: dict[str, typing.Any] | None = None,
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        ImageWriter.save(project_info.image, save_location)


class SaveAsNumpy(SaveBase):
    @classmethod
    def get_name(cls) -> str:
        return "Numpy Image (*.npy)"

    @classmethod
    def get_short_name(cls) -> str:
        return "numpy_image"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return [
            AlgorithmProperty(
                "squeeze",
                "Squeeze  array",
                False,
                help_text="Remove single-dimensional entries from the shape of an array",
            )
        ]

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: ProjectTuple,
        parameters: dict[str, typing.Any],
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        data = project_info.image.get_data()
        if parameters["squeeze"]:
            data = np.squeeze(data)
        np.save(save_location, data)


class SaveProfilesToJSON(SaveBase):
    @classmethod
    def get_short_name(cls) -> str:
        return "json"

    @classmethod
    def save(
        cls,
        save_location: str | BytesIO | Path,
        project_info: typing.Any,
        parameters: dict[str, typing.Any],
        range_changed: typing.Callable[[int, int], typing.Any] | None = None,
        step_changed: typing.Callable[[int], typing.Any] | None = None,
    ) -> None:
        with open(save_location, "w", encoding="utf-8") as ff:
            json.dump(project_info, ff, cls=PartSegEncoder, indent=2)

    @classmethod
    def get_name(cls) -> str:
        return "Segment profile (*.json)"

    @classmethod
    def get_fields(cls) -> list[AlgorithmProperty | str]:
        return []


class SavePipelineToJSON(SaveProject):
    @classmethod
    def get_name(cls) -> str:
        return "Segment pipeline (*.json)"


save_dict = Register(
    SaveProject,
    SaveCmap,
    SaveXYZ,
    SaveAsTiff,
    SaveMaskAsTiff,
    SaveAsNumpy,
    SaveROIAsTIFF,
    SaveROIAsNumpy,
    class_methods=SaveBase.need_functions,
)
