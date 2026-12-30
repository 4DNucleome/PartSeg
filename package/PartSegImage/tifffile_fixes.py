import typing

import numpy as np
import tifffile.tifffile
from tifffile import TiffFile, TiffPage

if tifffile.tifffile.TiffPage.__module__ != "PartSegImage.tifffile_fixes":
    original_asarray = TiffPage.asarray

    def asarray(self: TiffPage, *args: typing.Any, **kwargs: typing.Any) -> np.ndarray:
        """
        Read page with progress info. Call original implementation and send info that page is read by
        call parameter less function `report_func` of parent.
        sample of usage in :py:meth:`ImageRead.read`.
        """
        # Because of TiffFrame usage
        res = original_asarray(self, *args, **kwargs)
        self.parent.report_func()
        return res

    def _dummy_report_func(self: TiffFile) -> None:
        """Do nothing. Dummy function for report_func."""

    TiffFile.report_func = _dummy_report_func
    tifffile.tifffile.TiffPage.asarray = asarray
