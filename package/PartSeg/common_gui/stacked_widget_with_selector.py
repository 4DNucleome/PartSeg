from qtpy.QtGui import QHideEvent, QShowEvent
from qtpy.QtWidgets import QComboBox, QStackedWidget, QWidget


class StackedWidgetWithSelector(QStackedWidget):
    """Stacked widget with selector which can be putted somewhere. Check show and hide event before usage."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.selector = QComboBox()
        self.selector.currentIndexChanged.connect(super().setCurrentIndex)

    # noinspection PyMethodOverriding
    def addWidget(self, widget: QWidget, name: str) -> None:
        """Register widget."""
        super().addWidget(widget)
        self.selector.addItem(name)

    def setCurrentIndex(self, p: int) -> None:
        self.selector.setCurrentIndex(p)

    # noinspection PyMethodOverriding
    def insertWidget(self, p: int, widget: QWidget, name: str) -> None:
        super().insertWidget(p, widget)
        self.selector.insertItem(p, name)

    def removeWidget(self, widget: QWidget) -> None:
        index = self.indexOf(widget)
        self.selector.removeItem(index)
        super().removeWidget(widget)

    def showEvent(self, _: QShowEvent) -> None:
        self.selector.setVisible(True)

    def hideEvent(self, _: QHideEvent) -> None:
        self.selector.setVisible(False)
