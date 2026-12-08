"""Qt editor for rectangular ROIs and measurements on original image pixels.

Maintenance guide
-----------------
This module contains stateless numerical functions (``_intensity_ranges`` and
``_measure_region``), private graphics components (``_AnalysisImageItem``,
``_Rectangle``, ``_ROIViewBox``), and the coordinating ``ROISelectorPyQtGraph``
dialog. ``_Edit`` and ``_Region`` implement geometry history. The public
``crop(image)`` function lives in ``crop.py``.

Conventions to preserve
-----------------------
* ``Limits`` means ``(y0, y1, x0, x1)`` with exclusive upper bounds for
  ``image[y0:y1, x0:x1]``. Qt uses position ``(x, y)`` and size ``(width, height)``.
* The image is held by reference and retains its dtype. Do not modify it
  externally while the editor is open: histograms and measurements are cached.
  Brightness and contrast change display levels only.
* Block mean and standard deviation reductions use ``float32``; moments are
  combined using Python scalars. Area includes all pixels, whereas intensity
  statistics exclude NaN and infinity.
* All graphics operations run on the main thread. Numerical functions can be
  used without creating a QApplication.

Editing workflow
----------------
1. A background drag creates a preview; releasing it calls ``add_roi`` to
   record a command. Existing ROI moves and resizes use native RectROI signals.
2. ``_region_changed`` adjusts geometry and schedules measurements. It does
   not record commands while the drag continues.
3. ``_region_finished`` records one command if the limits changed. QUndoStack
   calls ``redo`` when the command is pushed.
4. ``_apply_region`` updates graphics, table rows, and selection. ``_applying``
   and QSignalBlocker prevent undo/redo changes from being recorded again.

Where to make changes
---------------------
* Layout and controls: ``_build_*`` methods. Preserve initialization order;
  call ``_initialize_display`` after creating the widgets.
* Colors: ``_set_style``, ``_Rectangle``, and ``select_roi``.
* Histogram/Auto: ``_intensity_ranges`` (up to 256 × 256 sampled pixels,
  512 bins, and 0.5/99.5 percentiles).
* Brightness/contrast: ``_adjust_levels``. Route all level changes through
  ``_set_levels`` to synchronize the image, controls, and last valid range.
* Measurements: ``_measure_region``. If its return tuple changes, also update
  ``_flush_measurements`` and the columns in ``_build_table``.
* Measurement frequency: the constructor's 40 ms timer; statistics process
  blocks of up to 262144 pixels in ``_measure_region``.
* Actions and shortcuts: ``_build_actions``. Reuse the same QAction instances
  in the toolbar and menu; do not register duplicate key combinations.
* History: ``_Edit`` and ``_apply_region``. Store geometry, never images;
  QUndoStack currently retains up to 200 commands.

Compatibility casts are confined to Qt/NumPy boundaries. They do not remove
runtime checks: some Pylance versions infer a different Qt binding or an
incompatible ufunc protocol signature.

Validation
----------
Run ``python -m unittest discover -s tests -p test_roi_selector.py`` from the
repository root with NumPy, PySide6, and pyqtgraph installed. Tests cover
numerical functions, mouse input, shortcuts, history, levels, and lifecycle.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from math import ceil, isfinite, sqrt
from threading import current_thread, main_thread
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast

import numpy as np
from numpy.typing import NDArray
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent, MouseDragEvent

Limits = Tuple[int, int, int, int]
Levels = Tuple[float, float]
ImageArray = NDArray[np.number[Any]]
Histogram = Tuple[NDArray[Any], NDArray[np.intp]]
Measurements = Tuple[float, float, int, float, float]
_CLIPBOARD_TYPE = "application/x-shimexpy-rect-roi"


def _intensity_ranges(image: ImageArray) -> Tuple[Levels, Levels, Histogram]:
    """Compute display ranges and a histogram without creating a Qt application.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty real numeric 2D image, already validated by the caller.
        Data is accessed through views and is not modified.

    Returns
    -------
    full : tuple of float
        Finite minimum and maximum of the entire image. For constant images,
        the upper bound is expanded to produce a non-degenerate range.
    auto : tuple of float
        The 0.5 and 99.5 percentiles of up to 65536 sampled pixels. Falls back
        to ``full`` when the finite sample is empty or constant.
    histogram : tuple of numpy.ndarray
        Left bin edges and counts for 512 bins of the finite sample. These
        counts describe the sample, not the entire image.

    Notes
    -----
    The full range is reduced in row groups to avoid copying the image. When
    there are no finite values, returns ``(0, 1)`` ranges and a histogram with
    two positions and zero counts. No state is retained between calls.
    """
    # Full range is reduced in row chunks, avoiding a full-image finite
    # mask/copy. Percentiles use a bounded, strided sample (~65k values).
    low, high = float("inf"), float("-inf")
    rows = max(1, 262144 // image.shape[1])
    for first in range(0, image.shape[0], rows):
        block = image[first:first + rows]
        if block.dtype.kind == "f":
            # Some NumPy/Pylance versions disagree on ndarray's ufunc
            # protocol signature. Keep the compatibility cast local.
            finite = np.isfinite(cast(Any, block))
            if finite.any():
                low = min(low, float(np.min(block, where=finite, initial=np.inf)))
                high = max(high, float(np.max(block, where=finite, initial=-np.inf)))
        else:
            low = min(low, float(block.min()))
            high = max(high, float(block.max()))
    if not isfinite(low):
        histogram_data = (np.array([0., 1.]), np.array([0, 0]))
        return (0., 1.), (0., 1.), histogram_data
    full = (low, high) if high > low else (low, low + max(1., abs(low) * 1e-6))
    row_step = max(1, ceil(image.shape[0] / 256))
    column_step = max(1, ceil(image.shape[1] / 256))
    sample = image[::row_step, ::column_step]
    finite_sample = sample[np.isfinite(cast(Any, sample))]
    histogram, edges = np.histogram(finite_sample, bins=512, range=full)
    histogram_data = (edges[:-1], histogram)
    if finite_sample.size:
        a, b = np.percentile(finite_sample, (0.5, 99.5))
        auto = (float(a), float(b)) if b > a else full
    else:
        auto = full
    return full, auto, histogram_data


def _measure_region(region: ImageArray) -> Measurements:
    """Compute statistics from a view of original image pixels in blocks.

    Parameters
    ----------
    region : numpy.ndarray
        Real numeric 2D region with both dimensions greater than zero.
        Non-contiguous views are supported; data is not modified or resampled.

    Returns
    -------
    measurements : tuple
        ``(std, mean, area, maximum, minimum)``. ``std`` is the population
        standard deviation (``ddof=0``); ``area`` is the total pixel count.
        NaN and infinity are excluded from intensity statistics. All four
        intensity statistics are NaN if no finite values remain.

    Notes
    -----
    NumPy mean/std reductions use float32. Their moments are combined with
    Python scalars, accounting for differences between block means; averaging
    block standard deviations is insufficient. Blocks contain at most 262144
    pixels. The entire region is never converted to another dtype.
    """
    # Merge block moments using float32 reductions and bounded scratch arrays,
    # including when the ROI spans a very large or non-contiguous array.
    count, mean, m2 = 0, 0., 0.
    minimum, maximum = float("inf"), float("-inf")
    row_step = max(1, 262144 // region.shape[1])
    column_step = min(region.shape[1], 262144)
    for row in range(0, region.shape[0], row_step):
        for column in range(0, region.shape[1], column_step):
            values = region[row:row + row_step, column:column + column_step]
            if values.dtype.kind == "f":
                finite = np.isfinite(cast(Any, values))
                if not finite.all():
                    values = values[finite]
            size = values.size
            if not size:
                continue
            block_mean = float(np.mean(values, dtype=np.float32))
            block_std = float(np.std(values, dtype=np.float32))
            total = count + size
            delta = block_mean - mean
            m2 += block_std * block_std * size + delta * delta * count * size / total
            mean += delta * size / total
            count = total
            minimum = min(minimum, float(np.min(values)))
            maximum = max(maximum, float(np.max(values)))
    if count:
        return sqrt(max(0., m2 / count)), mean, region.size, maximum, minimum
    return float("nan"), float("nan"), region.size, float("nan"), float("nan")


@dataclass(frozen=True)
class _Region:
    """Immutable snapshot of an ROI identifier and its limits.

    ``identifier`` survives undo/redo. ``limits`` follows NumPy order and spans
    at least one pixel along each axis when created by the editor.
    """
    identifier: int
    limits: Limits


class _Edit(QtGui.QUndoCommand):
    """Reversible geometry command that never copies images or statistics.

    ``before=None`` represents creation; ``after=None`` represents deletion.
    Two snapshots represent a move or resize. Graphics changes are centralized
    in ``_apply_region``.
    """

    def __init__(self, editor: ROISelectorPyQtGraph, before: Optional[_Region],
                 after: Optional[_Region], text: str) -> None:
        """Store the editor, previous/new snapshots, and history label."""
        super().__init__(text)
        self.editor, self.before, self.after = editor, before, after

    def redo(self) -> None:
        """Apply the new state; QUndoStack also calls this when pushing a command."""
        self.editor._apply_region(self.before, self.after)

    def undo(self) -> None:
        """Restore the previous state through the same update path."""
        self.editor._apply_region(self.after, self.before)


class _AnalysisImageItem(pg.ImageItem):
    """ImageItem with a precomputed finite-only histogram for a fixed image.

    Avoids histogram recomputation and NaN/Inf bin warnings. If image replacement
    is added in the future, this cache must also be refreshed.
    """

    def __init__(self, histogram: Histogram) -> None:
        """Store the histogram and use row-major axes: Y rows, X columns."""
        self._histogram = histogram
        super().__init__(axisOrder="row-major")

    def getHistogram(self, bins: Any = "auto", step: Any = "auto",
                     perChannel: bool = False, targetImageSize: int = 200,
                     **kwargs: Any) -> Union[Histogram, List[Histogram]]:
        """Return the cached histogram using pyqtgraph's expected signature.

        ``bins``, ``step``, ``targetImageSize``, and ``kwargs`` are accepted for
        compatibility but do not recompute bins. ``perChannel=True`` wraps the same
        histogram in a list; this editor supports 2D images only.
        """
        return [self._histogram] if perChannel else self._histogram


class _Rectangle(pg.RectROI):
    """Native axis-aligned RectROI with four corner handles and an ID label.

    Position and size use original image pixels. The editor connects editing
    signals and controls which handles are visible.
    """
    def __init__(self, editor: ROISelectorPyQtGraph, region: _Region) -> None:
        """Create geometry from a snapshot and constrain it to the image bounds.

        ``resizable=False`` disables Shift-drag scaling of the body; the four native
        corner handles still allow resizing.
        """
        self.editor = editor
        self.identifier = region.identifier
        y0, y1, x0, x1 = region.limits
        super().__init__((x0, y0), (x1 - x0, y1 - y0),
                         maxBounds=QtCore.QRectF(0, 0, editor.original_width,
                                                editor.original_height),
                         rotatable=False, resizable=False, invertible=False,
                         translateSnap=True, scaleSnap=True, snapSize=1,
                         pen=pg.mkPen("#7aa2f7", width=1.5),
                         hoverPen=pg.mkPen("#c4b5fd", width=2),
                         handlePen=pg.mkPen("#e6e9ef"),
                         handleHoverPen=pg.mkPen("#fbbf24"))
        # RectROI supplies one handle. Use the same native scale mechanism at
        # all four corners, with the opposite corner held fixed.
        for handle in list(self.getHandles()):
            self.removeHandle(handle)
        for corner in ((0, 0), (0, 1), (1, 0), (1, 1)):
            self.addScaleHandle(corner, (1 - corner[0], 1 - corner[1]))
        self.setAcceptedMouseButtons(cast(Any, QtCore.Qt.MouseButton.LeftButton |
                                             QtCore.Qt.MouseButton.RightButton))
        self.label = pg.TextItem(f"ROI-{region.identifier}", color="#e6e9ef",
                                 anchor=(0, 1), fill=pg.mkBrush("#20232b"))
        self.label.setParentItem(self)
        self.label.setAcceptedMouseButtons(cast(Any, QtCore.Qt.MouseButton.NoButton))

    def mouseClickEvent(self, ev: MouseClickEvent) -> None:
        """Select this ROI and open the shared context menu on right-click."""
        self.editor.select_roi(self.identifier)
        if ev.button() == QtCore.Qt.MouseButton.RightButton:
            ev.accept()
            self.editor.show_context_menu(cast(QtCore.QPoint, ev.screenPos().toPoint()))
        else:
            super().mouseClickEvent(ev)


class _ROIViewBox(pg.ViewBox):
    """Viewer that reserves background left-drags for drawing ROIs.

    Other navigation is delegated to ViewBox. ``preview`` is temporary and does
    not participate in measurements or history.
    """
    def __init__(self, editor: ROISelectorPyQtGraph) -> None:
        """Attach the editor and lock the pixel aspect ratio."""
        super().__init__(lockAspect=True, enableMenu=False)
        self.editor = editor
        self.preview: Optional[pg.ROI] = None

    def mouseDragEvent(self, ev: MouseDragEvent, axis: Optional[int] = None) -> None:
        """Update a preview or delegate the gesture to native navigation.

        Only the end of a non-degenerate drawing calls ``add_roi``, so one creation
        drag produces one history command.
        """
        if ev.button() != QtCore.Qt.MouseButton.LeftButton or not self.editor.draw_action.isChecked():
            super().mouseDragEvent(ev, axis=axis)
            return
        ev.accept()
        start = self.mapSceneToView(ev.buttonDownScenePos())
        end = self.mapSceneToView(ev.scenePos())
        limits = self.editor._drag_limits(start, end)
        y0, y1, x0, x1 = limits
        if self.preview is None:
            self.preview = pg.ROI((x0, y0), pg.Point(x1 - x0, y1 - y0),
                                  movable=False, pen=pg.mkPen("#fbbf24", width=2))
            self.addItem(self.preview)
        self.preview.setPos((x0, y0))
        self.preview.setSize((x1 - x0, y1 - y0))
        if ev.isFinish():
            self.cancel_preview()
            if x1 > x0 and y1 > y0:
                self.editor.add_roi(limits)

    def cancel_preview(self) -> None:
        """Remove the temporary rectangle without creating or deleting committed ROIs."""
        if self.preview is not None:
            self.removeItem(self.preview)
            self.preview = None


class ROISelectorPyQtGraph(QtWidgets.QDialog):
    """Dialog for selecting, editing, and measuring rectangular ROIs.

    Parameters
    ----------
    image : numpy.ndarray
        Non-empty real 2D image. Held by reference with its original dtype;
        the caller must not modify it while the dialog is open.
    display_max_size : int, default 800
        Reference size for the initial window dimensions, in Qt pixels.
        Does not limit zoom, resize image data, or scale ROI coordinates.

    Attributes
    ----------
    image : numpy.ndarray
        Original data shared by the viewer and measurements.
    roi_items : dict of int to _Rectangle
        Live graphics objects indexed by stable identifier.
    selected_id : int or None
        Identifier selected in both the viewer and table.
    undo_stack : PySide6.QtGui.QUndoStack
        History limited to 200 geometry commands.
    roi_coords : list of tuple of int
        Current ``(y0, y1, x0, x1)`` limits in identifier order.

    Notes
    -----
    ``_regions`` stores geometry committed to history; during a drag, ``roi_items``
    may contain newer limits. ``_dirty`` tracks pending ROIs, and ``_stats_limits``
    avoids remeasuring unchanged limits. ``_applying`` guards state restoration
    so that it cannot create new commands.

    ``_full_levels`` is the Reset range; ``_auto_levels`` is the Auto range;
    ``_display_levels`` stores the last valid range; ``_slider_levels`` is the
    neutral baseline for brightness/contrast formulas. Keep these states distinct.

    Use ROIs accepts the dialog; cancelling or closing rejects it. ``roi_coords``
    exposes the current state even after rejection: the public ``crop`` function
    is responsible for returning ``[]`` in that case.
    """

    def __init__(self, image: ImageArray, display_max_size: int = 800) -> None:
        """Validate data and thread, reuse QApplication, and build the editor.

        Raises
        ------
        ValueError
            Empty/non-2D image or non-positive initial window size.
        TypeError
            Intensities are not real integers or floating-point values.
        RuntimeError
            Incompatible Qt binding, a QCoreApplication without widgets, or a call
            outside the main/GUI thread. Checks precede QApplication creation.
        """
        image = np.asarray(image)
        if image.ndim != 2 or not image.size:
            raise ValueError("image must be a non-empty two-dimensional array")
        if image.dtype.kind not in "uif":
            raise TypeError("image must contain real numeric intensities")
        if display_max_size <= 0:
            raise ValueError("display_max_size must be positive")
        if pg.Qt.QT_LIB != "PySide6":
            raise RuntimeError("The ROI editor requires pyqtgraph to use PySide6; a different Qt binding is already loaded")
        # Check before mkQApp: creating QApplication in a worker makes that
        # worker its Qt thread, so a check after creation cannot catch it.
        if current_thread() is not main_thread():
            raise RuntimeError("ROI selection must run on the main GUI thread")
        application = QtWidgets.QApplication.instance()
        if application is not None and not isinstance(application, QtWidgets.QApplication):
            raise RuntimeError("ROI selection requires QApplication, not QCoreApplication")
        if application is not None and QtCore.QThread.currentThread() != application.thread():
            raise RuntimeError("ROI selection must run on the Qt GUI thread")
        self._application = cast(QtWidgets.QApplication, application or pg.mkQApp("Shimexpy"))
        super().__init__()
        self.image = image  # no dtype conversion or full-image copy
        self.original_height, self.original_width = image.shape
        self._regions: Dict[int, _Region] = {}
        self.roi_items: Dict[int, _Rectangle] = {}
        self._stats_limits: Dict[int, Limits] = {}
        self._dirty: set[int] = set()
        self._next_identifier = 1
        self.selected_id: Optional[int] = None
        self._applying = False
        self.undo_stack = QtGui.QUndoStack(self)
        self.undo_stack.setUndoLimit(200)
        self._measurement_timer = QtCore.QTimer(self)
        self._measurement_timer.setSingleShot(True)
        self._measurement_timer.setInterval(40)
        self._measurement_timer.timeout.connect(self._flush_measurements)
        self.setWindowTitle("Shimexpy · ROI analysis")
        self.resize(max(1000, display_max_size + 520), max(620, display_max_size))
        self._full_levels, self._auto_levels, self._histogram_data = _intensity_ranges(self.image)
        self._display_levels = self._full_levels
        self._build_actions()
        self._build_ui()
        self._set_style()
        self._connect_clipboard()
        self.undo_stack.canUndoChanged.connect(self._update_actions)
        self.undo_stack.canRedoChanged.connect(self._update_actions)
        self._update_actions()

    @property
    def roi_coords(self) -> List[Limits]:
        """Read current graphics limits without accepting the dialog or copying image data.

        Results are ordered by identifier and use exclusive upper bounds. Reading
        this property neither changes history nor triggers new measurements.
        """
        return [self._item_limits(self.roi_items[key]) for key in sorted(self._regions)]

    def _build_actions(self) -> None:
        """Create one instance per action with native platform shortcuts.

        Toolbar and menus share these actions. When adding shortcuts, avoid duplicate
        registrations and preserve the WidgetWithChildrenShortcut context.
        """
        def action(text: str, callback: Callable[[], None],
                   key: Optional[QtGui.QKeySequence.StandardKey] = None) -> QtGui.QAction:
            """Register an action on the dialog with a callback and optional standard shortcuts."""
            result = QtGui.QAction(text, self)
            if key is not None:
                result.setShortcuts(QtGui.QKeySequence.keyBindings(key))
            result.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            result.triggered.connect(callback)
            self.addAction(result)
            return result

        self.draw_action = action("Draw ROI", lambda: None)
        self.draw_action.setCheckable(True)
        self.draw_action.setChecked(True)
        self.draw_action.toggled.connect(lambda _: self.view.cancel_preview())
        self.copy_action = action("Copy ROI", self.copy_roi, QtGui.QKeySequence.StandardKey.Copy)
        self.paste_action = action("Paste ROI", self.paste_roi, QtGui.QKeySequence.StandardKey.Paste)
        self.duplicate_action = action("Duplicate ROI", self.duplicate_roi)
        self.delete_action = action("Delete ROI", self.delete_roi, QtGui.QKeySequence.StandardKey.Delete)
        # Include the physical Delete key even on platforms whose native
        # Delete binding uses Backspace or a modifier.
        self.delete_action.setShortcuts([QtGui.QKeySequence(text) for text in dict.fromkeys(
            key.toString() for key in self.delete_action.shortcuts() + [QtGui.QKeySequence("Delete")]
        )])
        self.undo_action = action("Undo", self.undo_stack.undo, QtGui.QKeySequence.StandardKey.Undo)
        self.redo_action = action("Redo", self.undo_stack.redo, QtGui.QKeySequence.StandardKey.Redo)
        self.redo_action.setShortcuts([QtGui.QKeySequence(text) for text in dict.fromkeys(
            key.toString() for key in self.redo_action.shortcuts() +
            [QtGui.QKeySequence("Ctrl+Shift+Z"), QtGui.QKeySequence("Ctrl+Y")]
        )])
        self.fit_action = action("Fit image", self.fit_image)

    def _build_ui(self) -> None:
        """Compose the layout, then connect the image, histogram, and levels.

        Build the viewer first, then the table and controls, and finally call
        ``_initialize_display``, which requires all those widgets to exist.
        """
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        self._build_header(root)
        root.addLayout(self._build_toolbar())

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)
        splitter.addWidget(cast(QtWidgets.QWidget, self._build_viewer()))
        sidebar = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(sidebar)
        side.setContentsMargins(10, 0, 0, 0)
        side.addWidget(self._build_table(), 1)
        side.addWidget(self._build_intensity_controls())
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([800, 530])

        root.addLayout(self._build_footer())
        self._initialize_display()

    def _build_header(self, root: QtWidgets.QVBoxLayout) -> None:
        """Add the title and interaction instructions to the root layout."""
        heading = QtWidgets.QLabel("ROI analysis")
        heading.setObjectName("heading")
        root.addWidget(heading)
        hint = QtWidgets.QLabel("Draw on the image · Drag ROIs to move · Drag corners to resize · Scroll to zoom")
        hint.setWordWrap(True)
        root.addWidget(hint)

    def _build_toolbar(self) -> QtWidgets.QHBoxLayout:
        """Build buttons for existing actions and connect the Draw/Pan toggle."""
        toolbar = QtWidgets.QHBoxLayout()
        for action in (self.draw_action, self.copy_action, self.paste_action,
                       self.duplicate_action, self.delete_action, self.undo_action,
                       self.redo_action, self.fit_action):
            button = QtWidgets.QToolButton()
            button.setDefaultAction(action)
            toolbar.addWidget(button)
        toolbar.addStretch()
        self.pan_button = QtWidgets.QToolButton()
        self.pan_button.setText("Pan")
        self.pan_button.setCheckable(True)
        self.pan_button.toggled.connect(lambda checked: self.draw_action.setChecked(not checked))
        self.draw_action.toggled.connect(lambda checked: self.pan_button.setChecked(not checked))
        toolbar.addWidget(self.pan_button)
        return toolbar

    def _build_viewer(self) -> pg.GraphicsLayoutWidget:
        """Create the canvas, ViewBox, and ImageItem without assigning image data yet.

        Inverting Y keeps the origin at the top left, matching NumPy. QWidget casts
        reconcile static types across Qt bindings.
        """
        self.canvas = pg.GraphicsLayoutWidget()
        self.canvas.setBackground("#15181e")
        self.canvas.setMinimumSize(260, 260)
        self.view = _ROIViewBox(self)
        self.canvas.addItem(self.view)
        self.view.invertY(True)
        self.view.setMouseMode(self.view.PanMode)
        self.image_item = _AnalysisImageItem(self._histogram_data)
        self.view.addItem(self.image_item)
        cast(QtWidgets.QWidget, self.canvas).setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.canvas.customContextMenuRequested.connect(
            lambda pos: self.show_context_menu(self.canvas.mapToGlobal(pos)))
        return self.canvas

    def _build_table(self) -> QtWidgets.QTableWidget:
        """Create the read-only table and connect selection and context-menu signals.

        Keep column order consistent with ``_flush_measurements``. The first cell
        stores the actual ROI identifier in Qt.UserRole.
        """
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["ROI", "Limits", "Std", "Mean", "Area", "Max", "Min"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._table_selection_changed)
        self.table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_context_menu)
        return self.table

    def _build_intensity_controls(self) -> QtWidgets.QGroupBox:
        """Build the horizontal histogram, limits, sliders, and Auto/Reset buttons.

        The histogram widget wraps a HistogramLUTItem, which owns its signals.
        It is connected to the image during display initialization.
        """
        intensity_box = QtWidgets.QGroupBox("Display intensity · original data unchanged")
        form = QtWidgets.QVBoxLayout(intensity_box)
        self.histogram = pg.HistogramLUTWidget(orientation="horizontal", gradientPosition="bottom")
        self.histogram.setMinimumHeight(155)
        self.histogram.setMaximumHeight(240)
        self.histogram.setToolTip("Histogram and Auto use up to 65,536 sampled pixels. Reset uses the full finite intensity range.")
        form.addWidget(cast(QtWidgets.QWidget, self.histogram))
        levels = QtWidgets.QFormLayout()
        self.minimum = self._level_spinbox()
        self.maximum = self._level_spinbox()
        levels.addRow("Minimum", cast(QtWidgets.QWidget, self.minimum))
        levels.addRow("Maximum", cast(QtWidgets.QWidget, self.maximum))
        form.addLayout(levels)
        self.minimum.sigValueChanged.connect(self._spin_levels_changed)
        self.maximum.sigValueChanged.connect(self._spin_levels_changed)
        self.brightness_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.contrast_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        levels.addRow("Brightness", self.brightness_slider)
        levels.addRow("Contrast", self.contrast_slider)
        self.brightness_slider.valueChanged.connect(self._adjust_levels)
        self.contrast_slider.valueChanged.connect(self._adjust_levels)
        buttons = QtWidgets.QHBoxLayout()
        auto_button = QtWidgets.QPushButton("Auto")
        auto_button.clicked.connect(self.auto_intensity)
        reset_button = QtWidgets.QPushButton("Reset")
        reset_button.clicked.connect(self.reset_intensity)
        buttons.addWidget(auto_button)
        buttons.addWidget(reset_button)
        form.addLayout(buttons)
        return intensity_box

    def _build_footer(self) -> QtWidgets.QHBoxLayout:
        """Create status, confirmation, and cancellation controls without additional windows."""
        footer = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("0 ROIs · Draw a rectangle to begin")
        footer.addWidget(self.status, 1)
        self.dialog_buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.dialog_buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Use ROIs")
        self.dialog_buttons.accepted.connect(self.accept)
        self.dialog_buttons.rejected.connect(self.reject)
        footer.addWidget(self.dialog_buttons)
        return footer

    def _initialize_display(self) -> None:
        """Assign the original image and connect the histogram after controls exist.

        Explicit levels prevent implicit ImageItem autoscaling. Initialization runs
        once per dialog.
        """
        self._slider_levels = self._full_levels
        self.image_item.setImage(self.image, autoLevels=False, levels=self._full_levels)
        self.histogram.setImageItem(self.image_item)
        self.histogram.setLevels(*self._full_levels)
        self.histogram.sigLevelsChanged.connect(self._histogram_levels_changed)
        self._sync_levels(self._full_levels)
        self.fit_image()

    @staticmethod
    def _level_spinbox() -> pg.SpinBox:
        """Create a level editor supporting scientific notation for small intensities."""
        return pg.SpinBox(value=0., bounds=(-1e100, 1e100),
                          siPrefix=False, decimals=9, step=1., minStep=1e-100)

    def _set_style(self) -> None:
        # Same palette as shimexpy_gui/assets/style.qss without a dependency on
        # the separately distributed GUI package or global application styling.
        """Apply the Shimexpy palette only to this dialog and its descendants."""
        self.setStyleSheet("""
            QDialog, QWidget { background: #1b1e25; color: #e6e9ef; }
            QLabel#heading { font-size: 23px; font-weight: 600; color: #7aa2f7; }
            QGroupBox { border: 1px solid #3b3f49; border-radius: 6px;
                        margin-top: 12px; padding-top: 14px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QToolButton, QPushButton { background: #2b2f38; border: 1px solid #3b3f49;
                                      border-radius: 5px; padding: 6px 9px; }
            QToolButton:checked, QPushButton:hover { background: #345997; }
            QToolButton:disabled, QPushButton:disabled { color: #6b7280; }
            QTableWidget { background: #20232b; alternate-background-color: #262a33;
                           gridline-color: #343945; selection-background-color: #345997; }
            QHeaderView::section { background: #2b2f38; padding: 7px; border: none; }
            QAbstractSpinBox { background: #2b2f38; padding: 4px; border: 1px solid #3b3f49; }
            QMenu { background: #20232b; border: 1px solid #3b3f49; }
            QMenu::item:selected { background: #345997; }
        """)

    def _sync_levels(self, levels: Levels) -> None:
        """Update minimum/maximum fields and step sizes without recursive signals.

        Does not change the image or slider baseline; ``_set_levels`` handles those.
        """
        for spin, value in zip((self.minimum, self.maximum), levels):
            with QtCore.QSignalBlocker(cast(QtCore.QObject, spin)):
                spin.setValue(value)
                spin.setSingleStep(max((levels[1] - levels[0]) / 100, 1e-100))

    def _set_levels(self, levels: Levels, reset_sliders: bool = True) -> None:
        """Synchronize all intensity controls using a valid display range.

        Parameters
        ----------
        levels : tuple of float
            Proposed minimum and maximum. Non-finite or maximum <= minimum ranges
            restore ``_display_levels`` in both the image and histogram.
        reset_sliders : bool, default True
            Use the new range as the neutral baseline and reset both sliders to zero.
            Pass False from slider callbacks to preserve positions and avoid drift.

        Notes
        -----
        Block signals on HistogramLUTItem, not its containing widget: blocking only
        the widget causes feedback that resets the sliders. Rejecting an invalid
        range preserves the baseline and slider positions.
        """
        low, high = levels
        if not isfinite(low) or not isfinite(high) or high <= low:
            # The histogram may already have applied the invalid range to the
            # image before notifying us. Restore every control from our cache.
            low, high = self._display_levels
            reset_sliders = False
        # Signals belong to HistogramLUTItem, not its QWidget wrapper.
        # Blocking the wrapper leaves a feedback loop that resets the sliders.
        with QtCore.QSignalBlocker(cast(QtCore.QObject, self.histogram.item)):
            self.histogram.setLevels(low, high)
        self.image_item.setLevels((low, high))
        self._display_levels = (low, high)
        self._sync_levels((low, high))
        if reset_sliders:
            self._slider_levels = (low, high)
            for slider in (self.brightness_slider, self.contrast_slider):
                with QtCore.QSignalBlocker(slider):
                    slider.setValue(0)

    def _histogram_levels_changed(self) -> None:
        """Receive a histogram change and establish a new neutral slider baseline."""
        self._set_levels(tuple(self.histogram.getLevels()))

    def _spin_levels_changed(self) -> None:
        """Apply both numeric fields together through ``_set_levels``."""
        self._set_levels((self.minimum.value(), self.maximum.value()))

    def _adjust_levels(self) -> None:
        """Transform baseline levels using brightness and contrast without changing pixels.

        Brightness shifts the center by fractions of the baseline width; positive
        values brighten the image. Contrast scales width by ``2 ** (-value / 25)``;
        positive values narrow it. Always derive levels from ``_slider_levels`` to
        avoid accumulating drift.
        """
        low, high = self._slider_levels
        span = high - low
        center = (low + high) / 2 - self.brightness_slider.value() * span / 100
        width = span * 2 ** (-self.contrast_slider.value() / 25)
        self._set_levels((center - width / 2, center + width / 2), reset_sliders=False)

    def auto_intensity(self) -> None:
        """Apply the precomputed percentiles and return sliders to their neutral positions."""
        self._set_levels(self._auto_levels)

    def reset_intensity(self) -> None:
        """Restore the full finite range without changing ROIs or history."""
        self._set_levels(self._full_levels)

    def fit_image(self) -> None:
        """Fit the original image with padding while preserving pixel aspect ratio."""
        self.view.setRange(xRange=(0, self.original_width),
                           yRange=(0, self.original_height), padding=0.02)

    def _bounded_limits(self, limits: Tuple[float, float, float, float]) -> Limits:
        """Round and shift limits to produce a valid ROI within image bounds.

        Preserves the requested size when it fits, with at least one pixel per axis;
        otherwise reduces it to the image size. Does not sort reversed endpoints:
        drawing endpoints are sorted first by ``_drag_limits``.
        """
        y0, y1, x0, x1 = (int(round(v)) for v in limits)
        width = min(self.original_width, max(1, x1 - x0))
        height = min(self.original_height, max(1, y1 - y0))
        x0 = max(0, min(self.original_width - width, x0))
        y0 = max(0, min(self.original_height - height, y0))
        return y0, y0 + height, x0, x0 + width

    def _drag_limits(self, start: Union[pg.Point, QtCore.QPointF],
                     end: Union[pg.Point, QtCore.QPointF]) -> Limits:
        """Sort, round, and clip two view points into NumPy limit order.

        May return zero width/height: callers must discard degenerate drawings before
        creating an ROI. Unlike ``_bounded_limits``, this does not force a one-pixel span.
        """
        x0, x1 = sorted((max(0, min(self.original_width, round(start.x()))),
                         max(0, min(self.original_width, round(end.x())))))
        y0, y1 = sorted((max(0, min(self.original_height, round(start.y()))),
                         max(0, min(self.original_height, round(end.y())))))
        return y0, y1, x0, x1

    def _item_limits(self, item: _Rectangle) -> Limits:
        """Convert Qt position/size into valid integer limits in original image coordinates."""
        pos, size = item.pos(), item.size()
        return self._bounded_limits((pos.y(), pos.y() + size.y(), pos.x(), pos.x() + size.x()))

    def add_roi(self, limits: Limits, text: str = "Create ROI") -> int:
        """Create an ROI through a reversible command and return its identifier.

        Identifiers increase monotonically and are not reused after undo or deletion.
        ``text`` labels the history entry and is also used for paste/duplicate actions.
        Limits are constrained before the command is pushed.
        """
        identifier = self._next_identifier
        self._next_identifier += 1
        self.undo_stack.push(_Edit(self, None, _Region(identifier, self._bounded_limits(limits)), text))
        return identifier

    def _apply_region(self, old: Optional[_Region], new: Optional[_Region]) -> None:
        """Materialize a history state in graphics, table rows, caches, and selection.

        ``new=None`` removes ``old``; otherwise creates or restores ``new``. Only
        commands should use this path for committed changes. ``_applying`` is reset
        in finally so that subsequent user edits cannot remain blocked.
        """
        self._applying = True
        try:
            if new is None and old is not None:
                identifier = old.identifier
                item = self.roi_items.pop(identifier)
                self.view.removeItem(item)
                self._regions.pop(identifier)
                self._stats_limits.pop(identifier, None)
                self._dirty.discard(identifier)
                if self.selected_id == identifier:
                    self.selected_id = None
            elif new is not None:
                self._regions[new.identifier] = new
                if new.identifier not in self.roi_items:
                    item = _Rectangle(self, new)
                    self.roi_items[new.identifier] = item
                    self.view.addItem(item)
                    item.sigRegionChangeStarted.connect(lambda _, key=new.identifier: self.select_roi(key))
                    item.sigRegionChanged.connect(lambda _, key=new.identifier: self._region_changed(key))
                    item.sigRegionChangeFinished.connect(lambda _, key=new.identifier: self._region_finished(key))
                self._set_item_limits(self.roi_items[new.identifier], new.limits)
                self._dirty.add(new.identifier)
            self._sync_rows()
            self.select_roi(new.identifier if new is not None else self.selected_id)
        finally:
            self._applying = False
        self._flush_measurements()
        self._update_actions()

    @staticmethod
    def _set_item_limits(item: _Rectangle, limits: Limits) -> None:
        """Apply position and size together without propagating editing signals.

        Used for restoration and pixel alignment; never push history commands here.
        """
        y0, y1, x0, x1 = limits
        with QtCore.QSignalBlocker(cast(QtCore.QObject, item)):
            item.setPos((x0, y0), update=False)
            item.setSize((x1 - x0, y1 - y0))

    def _region_changed(self, identifier: int) -> None:
        """Align live geometry and schedule measurements during a drag.

        Do not change ``_regions`` here: it must retain the previous state until
        ``_region_finished``. The timer groups rapid updates.
        """
        if self._applying:
            return
        item = self.roi_items[identifier]
        limits = self._item_limits(item)
        self._set_item_limits(item, limits)
        self._dirty.add(identifier)
        if not self._measurement_timer.isActive():
            self._measurement_timer.start()

    def _region_finished(self, identifier: int) -> None:
        """Record changes from the committed state and flush pending measurements.

        Do not push a command when limits are unchanged. Separating this from
        ``_region_changed`` groups an entire move/resize into one undo action.
        """
        if self._applying:
            return
        before = self._regions[identifier]
        after = _Region(identifier, self._item_limits(self.roi_items[identifier]))
        if before != after:
            self.undo_stack.push(_Edit(self, before, after, f"Edit ROI-{identifier}"))
        self._flush_measurements()

    def _cell(self, row: int, column: int) -> QtWidgets.QTableWidgetItem:
        """Get a cell created by ``_sync_rows`` and assert that internal invariant."""
        cell = self.table.item(row, column)
        assert cell is not None, "ROI table cells must be initialized before access"
        return cell

    def _sync_rows(self) -> None:
        """Reconcile rows with identifiers without rebuilding unaffected measurements.

        Blocks selection signals while inserting/removing rows and updating status.
        Rows remain ordered by identifier.
        """
        keys = sorted(self._regions)
        with QtCore.QSignalBlocker(self.table):
            # Reconcile rows without rebuilding unaffected cells or statistics.
            for row in range(self.table.rowCount() - 1, -1, -1):
                if self._cell(row, 0).data(QtCore.Qt.ItemDataRole.UserRole) not in self._regions:
                    self.table.removeRow(row)
            for row, key in enumerate(keys):
                if row >= self.table.rowCount() or self._cell(row, 0).data(QtCore.Qt.ItemDataRole.UserRole) != key:
                    self.table.insertRow(row)
                    for column in range(7):
                        self.table.setItem(row, column, QtWidgets.QTableWidgetItem())
                    self._cell(row, 0).setText(f"ROI-{key}")
                    self._cell(row, 0).setData(QtCore.Qt.ItemDataRole.UserRole, key)
        count = len(keys)
        self.status.setText(f"{count} ROI{'s' if count != 1 else ''} · {self.original_width} × {self.original_height} px · {self.image.dtype}")

    def _flush_measurements(self) -> None:
        """Measure pending ROIs whose limits differ from the cache and update the table.

        Stops the timer and takes views of the original image. Qt.UserRole retains
        numeric values; visible text uses seven significant digits. Computation runs
        on the GUI thread. If image content changes, caching by coordinates alone
        is no longer sufficient.
        """
        self._measurement_timer.stop()
        dirty, self._dirty = self._dirty, set()
        keys = sorted(self._regions)
        for key in dirty:
            if key not in self.roi_items:
                continue
            limits = self._item_limits(self.roi_items[key])
            if self._stats_limits.get(key) == limits:
                continue
            self._stats_limits[key] = limits
            y0, y1, x0, x1 = limits
            region = self.image[y0:y1, x0:x1]  # view, not a resampled extraction
            stats = _measure_region(region)
            row = keys.index(key)
            texts = (str(limits), f"{stats[0]:.7g}", f"{stats[1]:.7g}",
                     str(stats[2]), f"{stats[3]:.7g}", f"{stats[4]:.7g}")
            for column, (text, value) in enumerate(zip(texts, (limits, *stats)), start=1):
                cell = self._cell(row, column)
                cell.setText(text)
                cell.setData(QtCore.Qt.ItemDataRole.UserRole, value)
                cell.setToolTip(str(value))

    def select_roi(self, identifier: Optional[int]) -> None:
        """Synchronize selection, color, stacking, visible handles, and table row.

        An unknown identifier or None clears selection. Table signals are blocked
        to prevent recursion through ``_table_selection_changed``.
        """
        self.selected_id = identifier if identifier in self.roi_items else None
        for key, item in self.roi_items.items():
            selected = key == self.selected_id
            color = "#fbbf24" if selected else "#7aa2f7"
            item.setPen(pg.mkPen(color, width=2.5 if selected else 1.5))
            item.hoverPen = pg.mkPen(color, width=2.5)
            item.label.setColor(color)
            item.setZValue(20 if selected else 10)
            for handle in item.getHandles():
                handle.setVisible(selected)
        with QtCore.QSignalBlocker(self.table):
            if self.selected_id is None:
                self.table.clearSelection()
            else:
                self.table.selectRow(sorted(self._regions).index(self.selected_id))
        self._update_actions()

    def _table_selection_changed(self) -> None:
        """Translate the selected row to an identifier and update the viewer."""
        rows = self.table.selectionModel().selectedRows()
        key = self._cell(rows[0].row(), 0).data(QtCore.Qt.ItemDataRole.UserRole) if rows else None
        self.select_roi(key)

    def _connect_clipboard(self) -> None:
        """Refresh action availability when the system clipboard changes."""
        self._application.clipboard().dataChanged.connect(self._update_actions)

    def _clipboard_limits(self) -> Optional[Limits]:
        """Read coordinates from Shimexpy JSON; return None for incompatible content.

        The ``type`` field identifies the format; ``limits`` must contain four integers
        with positive width and height. Destination image bounds are applied during
        paste, not while reading the clipboard.
        """
        try:
            payload = json.loads(self._application.clipboard().text())
            if not isinstance(payload, dict) or payload.get("type") != _CLIPBOARD_TYPE:
                return None
            values = payload.get("limits")
            if isinstance(values, list) and len(values) == 4 and all(type(value) is int for value in values):
                y0, y1, x0, x1 = values
                if y1 > y0 and x1 > x0:
                    return y0, y1, x0, x1
        except (ValueError, TypeError, OverflowError):
            pass
        return None

    def copy_roi(self) -> None:
        """Copy the format identifier and coordinates to JSON, never ROI image pixels.

        Does not create history or change selection. Does nothing without a selection.
        """
        if self.selected_id is not None:
            limits = self._item_limits(self.roi_items[self.selected_id])
            # Let Qt own the clipboard payload; no Python-owned QMimeData is
            # kept alive across application or interpreter shutdown.
            self._application.clipboard().setText(json.dumps(
                {"type": _CLIPBOARD_TYPE, "limits": limits}))

    def _offset_limits(self, limits: Limits) -> Limits:
        """Offset a copy by five pixels and constrain it to the image.

        A full-image ROI or one at a boundary may overlap the original exactly.
        """
        y0, y1, x0, x1 = limits
        return self._bounded_limits((y0 + 5, y1 + 5, x0 + 5, x1 + 5))

    def paste_roi(self) -> None:
        """Create a reversible ROI from clipboard coordinates; ignore invalid JSON."""
        limits = self._clipboard_limits()
        if limits is not None:
            self.add_roi(self._offset_limits(limits), "Paste ROI")

    def duplicate_roi(self) -> None:
        """Duplicate the selection with a new identifier and one history command."""
        if self.selected_id is not None:
            limits = self._item_limits(self.roi_items[self.selected_id])
            self.add_roi(self._offset_limits(limits), "Duplicate ROI")

    def delete_roi(self) -> None:
        """Delete the selection through history; do nothing without a selection."""
        if self.selected_id is not None:
            self.undo_stack.push(_Edit(self, self._regions[self.selected_id], None, "Delete ROI"))

    def _update_actions(self, *_: Any) -> None:
        """Enable actions based on selection, clipboard content, and history.

        Extra arguments are ignored to accept Qt signals carrying parameters.
        """
        selected = self.selected_id is not None
        for action in (self.copy_action, self.duplicate_action, self.delete_action):
            action.setEnabled(selected)
        self.paste_action.setEnabled(self._clipboard_limits() is not None)
        self.undo_action.setEnabled(self.undo_stack.canUndo())
        self.redo_action.setEnabled(self.undo_stack.canRedo())

    def show_context_menu(self, position: QtCore.QPoint) -> None:
        """Open the shared-action menu at global screen coordinates.

        QMenu.exec starts a local modal loop. Schedule deleteLater on exit so child
        menus do not accumulate; QAction instances belong to the editor and survive.
        """
        self._update_actions()
        menu = QtWidgets.QMenu(self)
        for action in (self.copy_action, self.paste_action, self.duplicate_action, self.delete_action):
            menu.addAction(action)
        menu.addSeparator()
        menu.addActions([self.undo_action, self.redo_action])
        menu.addSeparator()
        menu.addActions([self.draw_action, self.fit_action])
        try:
            menu.exec(position)
        finally:
            menu.deleteLater()

    def _table_context_menu(self, position: QtCore.QPoint) -> None:
        """Select the row under the cursor and convert its position to screen coordinates."""
        row = self.table.rowAt(position.y())
        if row >= 0:
            self.select_roi(self._cell(row, 0).data(QtCore.Qt.ItemDataRole.UserRole))
        self.show_context_menu(self.table.viewport().mapToGlobal(position))

    def accept(self) -> None:
        """Commit pending edits and close with QDialog.Accepted.

        An unfinished drawing preview is discarded rather than committed.
        """
        self.view.cancel_preview()
        for key in list(self.roi_items):
            self._region_finished(key)
        super().accept()

    def reject(self) -> None:
        """Discard the preview and close with QDialog.Rejected.

        Does not clear ``roi_coords``; ``crop`` checks the dialog result and returns
        an empty list on cancellation or window close.
        """
        self.view.cancel_preview()
        super().reject()

    def mainloop(self) -> int:
        """Run the dialog and return its acceptance/rejection code.

        Reuses QApplication without terminating the host application's event loop.
        Do not call from a worker; this dialog and its widgets belong to the GUI thread.
        """
        return self.exec()
