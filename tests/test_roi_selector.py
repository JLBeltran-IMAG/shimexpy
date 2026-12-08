"""ROI editor regressions; runs headlessly with unittest and the Qt test tools."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/shimexpy-mpl-tests")

import numpy as np
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

MODULE_PATH = Path(__file__).resolve().parents[1] / "shimexpy/shimexpy/utils/_roi_selector.py"
spec = importlib.util.spec_from_file_location("shimexpy_roi_editor_test", MODULE_PATH)
editor = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = editor
spec.loader.exec_module(editor)


class NumericalHelpersTests(unittest.TestCase):
    def test_numeric_helpers_run_without_a_qapplication(self):
        import subprocess
        script = """
import importlib.util, sys
import numpy as np
from PySide6 import QtWidgets
spec = importlib.util.spec_from_file_location('numerical_probe', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert QtWidgets.QApplication.instance() is None
image = np.array([[1., np.nan], [3., np.inf]], dtype=np.float32)
original = image.copy()
full, auto, histogram = module._intensity_ranges(image)
assert full == (1., 3.)
assert 1. <= auto[0] < auto[1] <= 3.
assert histogram[1].sum() == 2
assert module._measure_region(image) == (1., 2., 4, 3., 1.)
np.testing.assert_array_equal(image, original)
assert QtWidgets.QApplication.instance() is None
"""
        result = subprocess.run([sys.executable, '-c', script, str(MODULE_PATH)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_constant_and_nonfinite_numeric_inputs(self):
        for value in (0., np.nan, np.inf):
            image = np.full((4, 5), value, dtype=np.float32)
            full, auto, histogram = editor._intensity_ranges(image)
            self.assertGreater(full[1], full[0])
            self.assertEqual(auto, full)
            result = editor._measure_region(image)
            self.assertEqual(result[2], 20)
            if np.isfinite(value):
                self.assertEqual(result, (0., value, 20, value, value))
                self.assertEqual(histogram[1].sum(), 20)
            else:
                self.assertTrue(all(np.isnan(result[i]) for i in (0, 1, 3, 4)))
                self.assertEqual(histogram[1].sum(), 0)


class ROISelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.image = np.arange(1200, dtype=np.uint16).reshape(30, 40)
        self.window = editor.ROISelectorPyQtGraph(self.image, display_max_size=400)

    def tearDown(self):
        self.application.clipboard().clear()
        self.window.undo_stack.clear()
        self.window.close()
        self.window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        self.application.processEvents()

    def stats(self, row=0):
        return [self.window.table.item(row, col).data(QtCore.Qt.ItemDataRole.UserRole)
                for col in range(1, 7)]

    def test_raw_uint16_and_float32_statistics(self):
        for dtype in (np.uint16, np.float32):
            with self.subTest(dtype=dtype):
                self.window.image = self.image.astype(dtype)
                key = self.window.add_roi((2, 8, 3, 18))
                raw = self.window.image[2:8, 3:18]
                limits, std, mean, area, maximum, minimum = self.stats(len(self.window.roi_items) - 1)
                self.assertEqual(limits, (2, 8, 3, 18))
                np.testing.assert_allclose(
                    (std, mean), (raw.std(dtype=np.float64), raw.mean(dtype=np.float64)),
                    rtol=5 * np.finfo(np.float32).eps)
                self.assertEqual((area, maximum, minimum), (raw.size, raw.max(), raw.min()))
                self.assertEqual(len(self.window.roi_items[key].getHandles()), 4)
                self.assertFalse(self.window.roi_items[key].rotatable)

    def test_image_identity_and_display_independence(self):
        self.assertIs(self.window.image, self.image)
        self.assertTrue(np.shares_memory(self.window.image_item.image, self.image))
        original = self.image.copy()
        self.window.add_roi((2, 8, 3, 18))
        before = self.stats()
        self.window.brightness_slider.setValue(50)
        self.window.contrast_slider.setValue(75)
        self.window.minimum.setValue(-50)
        self.window.maximum.setValue(600)
        self.window.auto_intensity()
        self.window.reset_intensity()
        self.assertEqual(before, self.stats())
        np.testing.assert_array_equal(self.image, original)
        self.assertEqual(tuple(self.window.image_item.getLevels()), self.window._full_levels)

    def test_horizontal_histogram_and_persistent_brightness_contrast(self):
        histogram = self.window.histogram.item
        self.assertEqual(histogram.orientation, 'horizontal')
        self.assertEqual(histogram.gradientPosition, 'bottom')
        self.assertTrue(histogram.gradient.isVisible())
        original = self.image.copy()
        low, high = self.window._full_levels
        span = high - low
        self.window.brightness_slider.setValue(25)
        self.application.processEvents()
        self.assertEqual(self.window.brightness_slider.value(), 25)
        np.testing.assert_allclose(self.window.image_item.getLevels(),
                                   (low - span / 4, high - span / 4))
        self.window.contrast_slider.setValue(25)
        QtTest.QTest.qWait(50)
        self.assertEqual(self.window.brightness_slider.value(), 25)
        self.assertEqual(self.window.contrast_slider.value(), 25)
        expected = (low, low + span / 2)
        np.testing.assert_allclose(self.window.image_item.getLevels(), expected)
        np.testing.assert_allclose(histogram.getLevels(), expected)
        self.assertAlmostEqual(self.window.minimum.value(), expected[0])
        self.assertAlmostEqual(self.window.maximum.value(), expected[1])
        np.testing.assert_array_equal(self.image, original)
        # Direct histogram editing becomes the new neutral slider baseline.
        histogram.setLevels(low + 1, high - 1)
        self.assertEqual(self.window.brightness_slider.value(), 0)
        self.assertEqual(self.window.contrast_slider.value(), 0)
        self.window.reset_intensity()
        np.testing.assert_allclose(self.window.image_item.getLevels(), (low, high))

    def test_bounds_reverse_draw_and_single_pixel(self):
        limits = self.window._drag_limits(QtCore.QPointF(90, 60), QtCore.QPointF(-5, -8))
        self.assertEqual(limits, (0, 30, 0, 40))
        self.window.add_roi(limits)
        self.window.add_roi((29, 30, 39, 40))
        self.assertEqual(self.stats(1)[3], 1)
        self.window.add_roi((-10, 200, -30, 100))
        self.assertEqual(self.window.roi_coords[-1], (0, 30, 0, 40))
        item = self.window.roi_items[2]
        item.setPos((200, -20))
        self.assertEqual(self.window.roi_coords[1], (0, 1, 39, 40))
        self.assertEqual(tuple(item.pos()), (39, 0))

    def test_creation_duplicate_delete_and_history(self):
        first = self.window.add_roi((2, 8, 3, 18))
        second = self.window.add_roi((10, 15, 20, 25))
        self.assertEqual((first, second), (1, 2))
        self.window.duplicate_roi()
        duplicate = self.window.roi_coords[-1]
        self.assertEqual(self.window.table.rowCount(), 3)
        self.window.delete_roi()
        self.assertEqual(len(self.window.roi_coords), 2)
        self.window.undo_stack.undo()
        self.assertEqual(self.window.roi_coords[-1], duplicate)
        self.window.undo_stack.undo()
        self.assertEqual(self.window.roi_coords, [(2, 8, 3, 18), (10, 15, 20, 25)])
        self.window.undo_stack.redo()
        self.assertEqual(self.window.roi_coords[-1], duplicate)
        self.assertEqual(self.window.table.rowCount(), 3)
        self.window.undo_stack.undo()
        self.window.add_roi((0, 2, 0, 2))
        self.assertFalse(self.window.undo_stack.canRedo())
        self.assertEqual(max(self.window.roi_items), 4)

    def test_drag_and_resize_are_single_undo_actions(self):
        key = self.window.add_roi((2, 8, 3, 18))
        item = self.window.roi_items[key]
        for position in ((4, 3), (5, 4), (6, 5)):
            item.setPos(position, finish=False)
        self.assertEqual(self.window.undo_stack.count(), 1)
        item.stateChangeFinished()
        self.assertEqual(self.window.undo_stack.count(), 2)
        final = self.window.roi_coords
        self.window.undo_stack.undo()
        self.assertEqual(self.window.roi_coords, [(2, 8, 3, 18)])
        self.window.undo_stack.redo()
        self.assertEqual(self.window.roi_coords, final)
        for size in ((10, 4), (11, 5), (12, 6)):
            item.setSize(size, finish=False)
        item.stateChangeFinished()
        self.assertEqual(self.window.undo_stack.count(), 3)
        self.window.undo_stack.undo()
        self.assertEqual(self.window.roi_coords, final)

    def test_native_corner_handles_and_boundaries(self):
        key = self.window.add_roi((5, 15, 10, 20))
        cases = [((8, 3), (3, 15, 8, 20)), ((8, 17), (5, 17, 8, 20)),
                 ((22, 3), (3, 15, 10, 22)), ((22, 17), (5, 17, 10, 22))]
        for corner, (target, expected) in enumerate(cases):
            with self.subTest(corner=corner):
                item = self.window.roi_items[key]
                editor.ROISelectorPyQtGraph._set_item_limits(item, (5, 15, 10, 20))
                handle = item.getHandles()[corner]
                item.movePoint(handle, QtCore.QPointF(*target), coords='parent')
                self.assertEqual(self.window.roi_coords[0], expected)
                y0, y1, x0, x1 = self.window.roi_coords[0]
                self.assertTrue(0 <= y0 < y1 <= 30)
                self.assertTrue(0 <= x0 < x1 <= 40)
                self.assertEqual(item.angle(), 0)
        item.movePoint(item.getHandles()[-1], QtCore.QPointF(200, 300), coords='parent')
        y0, y1, x0, x1 = self.window.roi_coords[0]
        self.assertTrue(0 <= y0 < y1 <= 30 and 0 <= x0 < x1 <= 40)

    def test_table_selection_and_selected_handles(self):
        self.window.add_roi((0, 5, 0, 5))
        self.window.add_roi((10, 15, 10, 15))
        self.window.table.selectRow(0)
        self.assertEqual(self.window.selected_id, 1)
        self.assertTrue(all(h.isVisible() for h in self.window.roi_items[1].getHandles()))
        self.assertTrue(all(not h.isVisible() for h in self.window.roi_items[2].getHandles()))
        self.window.select_roi(2)
        self.assertEqual(self.window.table.selectionModel().selectedRows()[0].row(), 1)

    def test_clipboard_and_action_availability(self):
        self.assertFalse(self.window.copy_action.isEnabled())
        self.assertFalse(self.window.delete_action.isEnabled())
        self.assertFalse(self.window.undo_action.isEnabled())
        self.window.add_roi((20, 30, 30, 40))
        self.window.copy_roi()
        self.assertTrue(self.window.paste_action.isEnabled())
        self.window.paste_roi()
        self.assertEqual(len(self.window.roi_coords), 2)
        self.assertEqual(self.window.roi_coords[-1], (20, 30, 30, 40))
        self.application.clipboard().setText('not an ROI')
        self.assertFalse(self.window.paste_action.isEnabled())

    def test_shortcuts_do_not_register_ctrl_d_or_duplicate_sequences(self):
        shortcuts = [key.toString() for action in self.window.actions() for key in action.shortcuts()]
        self.assertNotIn('Ctrl+D', [key.toString() for key in self.window.duplicate_action.shortcuts()])
        self.assertEqual(len(shortcuts), len(set(shortcuts)))
        self.window.add_roi((2, 8, 3, 18))
        self.window.duplicate_action.trigger()
        self.assertEqual(len(self.window.roi_coords), 2)

    def test_real_keyboard_shortcuts(self):
        self.window.show()
        self.window.activateWindow()
        self.window.table.setFocus()
        QtTest.QTest.qWait(30)
        self.window.add_roi((2, 8, 3, 18))
        for key in (QtCore.Qt.Key.Key_C, QtCore.Qt.Key.Key_V):
            QtTest.QTest.keyClick(self.window.table, key, QtCore.Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(self.window.roi_coords), 2)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(self.window.roi_coords), 1)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Z,
                              QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(len(self.window.roi_coords), 2)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Delete)
        self.assertEqual(len(self.window.roi_coords), 1)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(self.window.roi_coords), 2)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)
        QtTest.QTest.keyClick(self.window.table, QtCore.Qt.Key.Key_Y, QtCore.Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(self.window.roi_coords), 2)

    def test_cache_avoids_recomputing_unchanged_limits(self):
        self.window.add_roi((2, 8, 3, 18))
        with patch.object(editor.np, 'std', wraps=np.std) as std:
            self.window.select_roi(1)
            self.window.brightness_slider.setValue(5)
            self.window._dirty.add(1)
            self.window._flush_measurements()
            self.assertEqual(std.call_count, 0)
            self.window.roi_items[1].setPos((4, 2))
            self.assertEqual(std.call_count, 1)

    def test_constant_and_nonfinite_data(self):
        for data in (np.zeros((4, 5), dtype=np.float32),
                     np.full((4, 5), np.nan, dtype=np.float32),
                     np.array([[1, np.nan], [3, np.inf]], dtype=np.float32)):
            with self.subTest(data=data.shape):
                other = editor.ROISelectorPyQtGraph(data)
                key = other.add_roi((0, data.shape[0], 0, data.shape[1]))
                self.assertEqual(other.roi_coords, [(0, data.shape[0], 0, data.shape[1])])
                self.assertGreater(other._full_levels[1], other._full_levels[0])
                other.close()
                other.deleteLater()

    def _point(self, x, y):
        return self.window.canvas.mapFromScene(
            self.window.view.mapViewToScene(QtCore.QPointF(x, y)))

    def _mouse_drag(self, start, end):
        viewport = self.window.canvas.viewport()
        QtTest.QTest.mousePress(viewport, QtCore.Qt.MouseButton.LeftButton, pos=self._point(*start))
        middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        QtTest.QTest.mouseMove(viewport, self._point(*middle), 15)
        QtTest.QTest.qWait(30)
        QtTest.QTest.mouseMove(viewport, self._point(*end), 15)
        QtTest.QTest.qWait(30)  # allow pyqtgraph's mouse-rate limiter to flush
        QtTest.QTest.mouseRelease(viewport, QtCore.Qt.MouseButton.LeftButton, pos=self._point(*end))
        QtTest.QTest.qWait(20)

    def test_real_mouse_drawing_moving_resizing_and_panning(self):
        self.window.show()
        QtTest.QTest.qWait(30)
        self.window.fit_image()
        QtTest.QTest.qWait(20)
        self._mouse_drag((5, 5), (15, 15))
        self.assertEqual(self.window.roi_coords, [(5, 15, 5, 15)])
        self._mouse_drag((10, 10), (12, 12))
        self.assertEqual(self.window.roi_coords, [(7, 17, 7, 17)])
        self.assertEqual(self.window.undo_stack.count(), 2)
        self._mouse_drag((17, 17), (20, 20))
        self.assertEqual(self.window.roi_coords, [(7, 20, 7, 20)])
        self.assertEqual(self.window.undo_stack.count(), 3)
        self.window.undo_stack.undo()
        self.assertEqual(self.window.roi_coords, [(7, 17, 7, 17)])
        self.window.pan_button.setChecked(True)
        previous = self.window.view.viewRange()
        self._mouse_drag((25, 22), (28, 24))
        self.assertEqual(len(self.window.roi_coords), 1)
        self.assertNotEqual(self.window.view.viewRange(), previous)
        # A wheel event is routed through the real view box.
        event = QtGui.QWheelEvent(QtCore.QPointF(self._point(20, 15)),
                                  QtCore.QPointF(self._point(20, 15)),
                                  QtCore.QPoint(), QtCore.QPoint(0, 120),
                                  QtCore.Qt.MouseButton.NoButton,
                                  QtCore.Qt.KeyboardModifier.NoModifier,
                                  QtCore.Qt.ScrollPhase.NoScrollPhase, False)
        previous = self.window.view.viewRange()
        self.application.sendEvent(self.window.canvas.viewport(), event)
        self.assertNotEqual(self.window.view.viewRange(), previous)

    def test_context_menu_uses_shared_actions_and_shortcuts(self):
        captured = []
        def capture():
            menu = self.application.activePopupWidget()
            captured.extend(menu.actions())
            menu.close()
        QtCore.QTimer.singleShot(0, capture)
        self.window.show_context_menu(QtCore.QPoint(0, 0))
        self.assertIn(self.window.copy_action, captured)
        self.assertIn(self.window.undo_action, captured)
        self.assertFalse(self.window.copy_action.isEnabled())
        self.assertTrue(self.window.copy_action.shortcuts())
        self.window.add_roi((2, 8, 3, 18))
        self.assertTrue(self.window.copy_action.isEnabled())
        self.assertTrue(self.window.undo_action.isEnabled())

    def test_crop_confirmation_cancellation_and_existing_application(self):
        # Load the public facade without importing unrelated scientific modules.
        import types
        package = types.ModuleType('roi_crop_test_package')
        package.__path__ = [str(MODULE_PATH.parent)]
        sys.modules[package.__name__] = package
        sys.modules[package.__name__ + '._roi_selector'] = editor
        crop_spec = importlib.util.spec_from_file_location(
            package.__name__ + '.crop', MODULE_PATH.parent / 'crop.py')
        crop_module = importlib.util.module_from_spec(crop_spec)
        crop_spec.loader.exec_module(crop_module)
        for finish in ('accept', 'reject', 'close'):
            with self.subTest(finish=finish):
                dialog = editor.ROISelectorPyQtGraph(self.image)
                dialog.add_roi((2, 8, 3, 18))
                dialog.add_roi((10, 20, 20, 30))
                self.assertIs(dialog._application, self.application)
                QtCore.QTimer.singleShot(0, getattr(dialog, finish))
                with patch.object(crop_module, 'ROISelectorPyQtGraph', return_value=dialog):
                    result = crop_module.crop(self.image)
                expected = [(2, 8, 3, 18), (10, 20, 20, 30)] if finish == 'accept' else []
                self.assertEqual(result, expected)
                dialog.undo_stack.clear()
                dialog.deleteLater()

    def test_large_strided_region_uses_bounded_statistics_buffers(self):
        image = np.arange(1200 * 1000, dtype=np.float32).reshape(1200, 1000)
        image[1, 1] = np.nan
        view = image[1:1199, 1:999]
        expected = view[np.isfinite(view)]
        with patch.object(editor.np, 'std', wraps=np.std) as std:
            result = editor._measure_region(view)
            self.assertGreater(std.call_count, 1)
            self.assertTrue(all(call.args[0].size <= 262144 for call in std.call_args_list))
        np.testing.assert_allclose(
            result[:2], (expected.std(dtype=np.float64), expected.mean(dtype=np.float64)),
            rtol=5 * np.finfo(np.float32).eps)
        self.assertEqual(result[2], view.size)
        self.assertEqual(result[3:], (float(expected.max()), float(expected.min())))

    def test_small_float32_levels_remain_editable(self):
        image = np.arange(20, dtype=np.float32).reshape(4, 5) * 1e-30
        dialog = editor.ROISelectorPyQtGraph(image)
        self.assertGreater(dialog.maximum.value(), dialog.minimum.value())
        dialog.minimum.setValue(2e-30)
        self.assertAlmostEqual(dialog.image_item.getLevels()[0] / 1e-30, 2.)
        dialog.close()
        dialog.deleteLater()

    def test_worker_thread_rejected_before_application_creation(self):
        import subprocess
        script = """
import importlib.util, sys, threading
from unittest.mock import patch
import numpy as np
from PySide6 import QtWidgets
spec = importlib.util.spec_from_file_location('thread_probe', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
errors = []
def run():
    try:
        module.ROISelectorPyQtGraph(np.ones((4, 4), dtype=np.float32))
    except RuntimeError as error:
        errors.append(str(error))
assert QtWidgets.QApplication.instance() is None
with patch.object(module.pg, 'mkQApp') as create:
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    create.assert_not_called()
assert len(errors) == 1 and 'main GUI thread' in errors[0], errors
assert QtWidgets.QApplication.instance() is None
"""
        result = subprocess.run([sys.executable, '-c', script, str(MODULE_PATH)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_levels_restore_last_valid_display_and_slider_state(self):
        self.window.brightness_slider.setValue(25)
        self.window.contrast_slider.setValue(20)
        expected = tuple(self.window.image_item.getLevels())
        self.window.histogram.setLevels(50, 50)
        np.testing.assert_allclose(self.window.histogram.getLevels(), expected)
        np.testing.assert_allclose(self.window.image_item.getLevels(), expected)
        self.assertEqual((self.window.minimum.value(), self.window.maximum.value()), expected)
        self.assertEqual(self.window.brightness_slider.value(), 25)
        self.assertEqual(self.window.contrast_slider.value(), 20)
        for invalid in ((100, 50), (float('nan'), 100), (0, float('inf'))):
            self.window._set_levels(invalid)
            np.testing.assert_allclose(self.window.histogram.getLevels(), expected)
            np.testing.assert_allclose(self.window.image_item.getLevels(), expected)
        self.window.reset_intensity()
        np.testing.assert_allclose(self.window.image_item.getLevels(), self.window._full_levels)

    def test_context_menus_are_released_without_deleting_shared_actions(self):
        count = len(self.window.findChildren(QtWidgets.QMenu))
        for _ in range(3):
            def close_menu():
                self.application.activePopupWidget().close()
            QtCore.QTimer.singleShot(0, close_menu)
            self.window.show_context_menu(QtCore.QPoint(0, 0))
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            self.assertEqual(len(self.window.findChildren(QtWidgets.QMenu)), count)
        self.window.add_roi((2, 8, 3, 18))
        self.window.duplicate_action.trigger()
        self.assertEqual(len(self.window.roi_coords), 2)

    def test_invalid_images(self):
        for image in (np.zeros(5), np.zeros((0, 3)), np.zeros((2, 3, 4))):
            with self.assertRaises(ValueError):
                editor.ROISelectorPyQtGraph(image)
        with self.assertRaises(TypeError):
            editor.ROISelectorPyQtGraph(np.ones((3, 4), dtype=complex))


if __name__ == '__main__':
    unittest.main()
