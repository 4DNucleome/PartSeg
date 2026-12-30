from collections.abc import Callable, Sequence
from typing import Any

from qtpy.QtCore import QThread
from qtpy.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

from PartSeg.common_backend.progress_thread import ExecuteFunctionThread, ProgressTread

try:
    from qtpy import QT5
except ImportError:  # pragma: no cover
    QT5 = True


class WaitingDialog(QDialog):
    def __init__(
        self,
        thread: QThread,
        text: str = "",
        parent: QWidget | None = None,
        exception_hook: Callable[[Exception], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        label = QLabel(text)
        self.exception_hook = exception_hook
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setDisabled(True)
        self._error_caught = False
        layout = QHBoxLayout()
        layout.addWidget(label)
        layout.addWidget(self.progress)
        layout.addWidget(self.cancel_btn)
        self.cancel_btn.clicked.connect(self.close)
        thread.finished.connect(self.accept_if_no_reject)
        self.thread_to_wait = thread
        self.setLayout(layout)
        self.setResult(QDialog.DialogCode.Accepted)
        if isinstance(thread, ProgressTread):
            thread.range_changed.connect(self.progress.setRange)
            thread.step_changed.connect(self.progress.setValue)
            thread.error_signal.connect(self.error_catch)

    def error_catch(self, error: Exception) -> None:
        self._error_caught = True
        self.reject()
        if self.exception_hook:
            self.exception_hook(error)
        else:
            raise error

    def accept_if_no_reject(self) -> None:
        if self._error_caught:
            self.reject()
        else:
            self.accept()

    if QT5:

        def exec(self) -> None:
            self.exec_()

    def exec_(self) -> int:
        self.thread_to_wait.start()
        return super().exec_()


class ExecuteFunctionDialog(WaitingDialog):
    thread_to_wait: ExecuteFunctionThread

    def __init__(
        self,
        fun: Callable[..., Any],
        args: Sequence[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        text: str = "",
        parent: QWidget | None = None,
        exception_hook: Callable[[Exception], Any] | None = None,
    ) -> None:
        thread = ExecuteFunctionThread(fun, args, kwargs)
        super().__init__(thread, text=text, parent=parent, exception_hook=exception_hook)

    def get_result(self) -> Any:
        return self.thread_to_wait.result

    def __repr__(self) -> str:
        return (
            f"ExecuteFunctionDialog({self.thread_to_wait.function.__name__}, {self.thread_to_wait.args}, "
            f"{self.thread_to_wait.kwargs}, {self.exception_hook})"
        )
