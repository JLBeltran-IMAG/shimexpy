# Utilities

## Image Cropping

`crop(image)` opens an interactive editor for multiple rectangular ROIs. Draw
on the image to create a region; drag its body to move it and its four corner
handles to resize it. Switch to **Pan** to navigate, scroll to zoom, or use
**Fit image** to restore the view. Select a region in the image or table to
copy, paste, duplicate, or delete it. Right-click for the context menu.

The histogram, display limits, brightness and contrast are integrated into the
window. **Auto** uses sampled 0.5–99.5 percentiles; **Reset** restores the full
finite intensity range. These controls do not modify the source array.
Measurements use original pixels: population standard deviation (`ddof=0`),
mean, pixel count, maximum and minimum. Non-finite intensities are excluded
from statistics; area includes every selected pixel. An all-non-finite ROI
reports NaN intensity statistics. Histogram and Auto use at most 65,536 pixels.

Mean and standard deviation reductions within each block use `float32`;
block moments are combined using Python scalars. The input array retains its
original data type. The editor holds a reference to that array, so do not
modify it externally while the window is open: the histogram and measurements
are cached and will not automatically reflect external changes.

Confirm with **Use ROIs** to return a list of `(y0, y1, x0, x1)` tuples, ordered
by identifier. Upper bounds are exclusive, as in NumPy slicing. Cancelling or
closing the window returns `[]`.

```py
from shimexpy import load_image, crop

image = load_image("sample.tif")
limits = crop(image)
cropped_images = [image[y0:y1, x0:x1] for y0, y1, x0, x1 in limits]
```

Use Ctrl+C/Ctrl+V to copy/paste, Delete to remove, Ctrl+Z to undo and
Ctrl+Shift+Z or Ctrl+Y to redo (native Command shortcuts on macOS). Each drag
or resize is one undo step. Copied coordinates can be pasted between editor
windows; pasted regions are constrained to the destination image.

The editor uses PySide6 and pyqtgraph, runs on the GUI thread, and reuses an
existing PySide6 QApplication. The original Tkinter `ROISelector` remains
available in `shimexpy.utils.crop`.

::: shimexpy.utils.crop
    options:
        show_root_heading: false
        show_root_toc_entry: false
        heading_level: 3

## Flat-Field Correction

::: shimexpy.utils.ffc
    options:
        show_root_heading: false
        show_root_toc_entry: false
        heading_level: 3

