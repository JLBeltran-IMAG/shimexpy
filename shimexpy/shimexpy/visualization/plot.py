"""
Visualization utilities for displaying and comparing contrast images.
"""

import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable


def plot_shi_conventional_output(
    contrasts: tuple[np.ndarray, np.ndarray, np.ndarray],
    pixel_size: float,
    unit: str = r"$\mu$m",
    figsize: tuple[float, float] = (15, 5),
    cmap: str = "gray",
):
    """
    Plot conventional SHI contrast images with spatial axes and colorbars.

    Parameters
    ----------
    contrasts : tuple of numpy.ndarray
        Three two-dimensional images in the order absorption, dark-field,
        and differential phase contrast (DPC). Images should have the same
        shape; spatial extents are calculated from the first image.
    pixel_size : float
        Physical size of a pixel along both spatial dimensions, expressed
        in `unit`.
    unit : str, optional
        Unit displayed in the spatial axis labels. Default is micrometers,
        formatted as ``r"$\\mu$m"``.
    figsize : tuple of float, optional
        Figure width and height in inches. Default is ``(15, 5)``.
    cmap : str, optional
        Matplotlib colormap applied to all images. Default is ``"gray"``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the three contrast images and their colorbars.
    axes : numpy.ndarray of matplotlib.axes.Axes
        One-dimensional array of shape ``(3,)`` containing the image axes.

    Notes
    -----
    Each image uses independent automatic intensity normalization and a
    separate colorbar. The spatial origin is at the upper-left corner,
    with x increasing rightward and y increasing downward.

    The function creates the figure without calling ``plt.show()``.
    """

    titles = ["Absorption", "Dark-field", "DPC"]
    height, width = contrasts[0].shape
    extent = [0, width * pixel_size, height * pixel_size, 0]

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    for axis, contrast, title in zip(axes, contrasts, titles):
        image = axis.imshow(contrast, cmap=cmap, extent=extent)
        axis.set_title(title)
        axis.set_xlabel(f"x ({unit})")
        axis.set_ylabel(f"y ({unit})")

        divider = make_axes_locatable(axis)
        colorbar_axis = divider.append_axes("right", size="5%", pad=0.1)
        fig.colorbar(image, cax=colorbar_axis)

    fig.subplots_adjust(wspace=0.45)
    return fig, axes




def plot_single_image(
    img: np.ndarray,
    px_size: float,
    unit: str = r"$\mu$m",
    title: str = "",
    figsize: tuple[float, float] = (6, 5),
    cmap: str = "gray",
):
    """
    Plot conventional SHI contrast images with spatial axes and colorbars.

    Parameters
    ----------
    contrasts : tuple of numpy.ndarray
        Three two-dimensional images in the order absorption, dark-field,
        and differential phase contrast (DPC). Images should have the same
        shape; spatial extents are calculated from the first image.
    pixel_size : float
        Physical size of a pixel along both spatial dimensions, expressed
        in `unit`.
    unit : str, optional
        Unit displayed in the spatial axis labels. Default is micrometers,
        formatted as ``r"$\\mu$m"``.
    figsize : tuple of float, optional
        Figure width and height in inches. Default is ``(15, 5)``.
    cmap : str, optional
        Matplotlib colormap applied to all images. Default is ``"gray"``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the three contrast images and their colorbars.
    axes : numpy.ndarray of matplotlib.axes.Axes
        One-dimensional array of shape ``(3,)`` containing the image axes.

    Notes
    -----
    Each image uses independent automatic intensity normalization and a
    separate colorbar. The spatial origin is at the upper-left corner,
    with x increasing rightward and y increasing downward.

    The function creates the figure without calling ``plt.show()``.
    """
    height, width = img.shape
    extent = [0, width * px_size, height * px_size, 0]

    fig, axis = plt.subplots(figsize=figsize, constrained_layout=True)

    image = axis.imshow(img, cmap=cmap, extent=extent) # type: ignore

    axis.set_title(title)
    axis.set_xlabel(f"x ({unit})")
    axis.set_ylabel(f"y ({unit})")

    divider = make_axes_locatable(axis)
    colorbar_axis = divider.append_axes("right", size="5%", pad=0.1)
    fig.colorbar(image, cax=colorbar_axis)

    return fig, axis


def plot_images(
    images: np.ndarray | tuple[np.ndarray, ...],
    pixel_size: float,
    unit: str = r"$\mu$m",
    titles: str | tuple[str, ...] | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "gray"
) -> tuple[Figure, np.ndarray]:
    """
    Plot one or multiple images with physical spatial axes and colorbars.

    This function provides a unified visualization interface for individual
    images and multicontrast outputs obtained from Spatial Harmonic Imaging
    (SHI).

    Parameters
    ----------
    images : np.ndarray or tuple of np.ndarray
        A two-dimensional image or a tuple of two-dimensional images
        to display side by side.
    pixel_size : float
        Physical pixel size along both spatial dimensions, expressed
        in `unit`.
    unit : str, optional
        Physical unit displayed in the spatial axis labels.
        Default is micrometers.
    titles : str or tuple of str or None, optional
        Image titles. If None and three images are provided, the default
        titles are "Absorption", "Dark-field", and "DPC".
        Default is None.
    figsize : tuple of float or None, optional
        Figure width and height in inches. If None, the figure size
        is determined automatically from the number of images.
    cmap : str, optional
        Matplotlib colormap applied to all images. Default is "gray".

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the images and their corresponding colorbars.
    axes : np.ndarray
        One-dimensional array containing the image axes.

    Raises
    ------
    ValueError
        If no images are provided, an image is not two-dimensional,
        or the number of titles does not match the number of images.

    Notes
    -----
    Each image uses independent automatic intensity normalization
    and a separate colorbar.

    Spatial coordinates are expressed in physical units, with the
    origin at the upper-left corner.

    The figure is created without calling `plt.show()`.

    Examples
    --------
    Visualize a single image.

    ```py
    from shimexpy import load_image, plot_images

    image = load_image("sample.tif")
    fig, axes = plot_images(image, pixel_size=50, titles="Sample")
    ```

    Visualize the conventional SHI multicontrast output.

    ```py
    fig, axes = plot_images(
        (absorption, dark_field, dpc),
        pixel_size=50
    )
    ```
    """
    if isinstance(images, np.ndarray):
        images = (images,)

    n = len(images)

    if n == 0 or any(img.ndim != 2 for img in images):
        raise ValueError("Provide at least one 2D image.")

    if titles is None:
        titles = ("Absorption", "Dark-field", "DPC") if n == 3 else ("",) * n
    elif isinstance(titles, str):
        titles = (titles,)

    if len(titles) != n:
        raise ValueError("The number of titles must match the number of images.")

    if figsize is None:
        figsize = (6, 5) if n == 1 else (5 * n, 5)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    axes = np.atleast_1d(axes)

    for axis, img, title in zip(axes, images, titles):
        height, width = img.shape
        extent = [0, width * pixel_size, height * pixel_size, 0]

        im = axis.imshow(img, cmap=cmap, extent=extent, origin="upper")
        axis.set_title(title)
        axis.set_xlabel(f"x ({unit})")
        axis.set_ylabel(f"y ({unit})")

        divider = make_axes_locatable(axis)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        fig.colorbar(im, cax=cax)

    fig.tight_layout()

    return fig, axes


# --------------------------------------------------------------------------

def contrast_stretching(
    image: np.ndarray,
    p_low: float = 2,
    p_high: float = 98
):
    """
    Contrast stretching based on percentiles p_low and p_high.

    Parameters
    ----------
    image : np.ndarray
        Input 2D image (any numeric dtype).
    p_low (lower percentile): float
        Lower percentile (default = 2.0).
    p_high (higher percentile): float
        Upper percentile (default = 98.0).

    Returns
    -------
    np.ndarray
        Image rescaled after percentile stretching.
    """
    img = image.astype(np.float32)

    # Compute percentiles
    p2, p98 = np.percentile(img, (p_low, p_high))

    # Stretch
    img_stretched = rescale_intensity(img, in_range=(p2, p98)) # type: ignore

    return img_stretched


def plot_realspace_harmonics(
    scat_da: xr.DataArray,
    plot_orientation: str = "horizontal",
) -> Figure:
    """
    Plot eight real-space harmonic images in opposite-order pairs.

    Parameters
    ----------
    scat_da : xr.DataArray
        Scattering data array with harmonics (harmonic, y, x).
    plot_orientation : {"horizontal", "vertical"}
        "horizontal" -> 2 x 4
        "vertical"   -> 4 x 2
    """

    harmonic_pairs = [
        ("harmonic_horizontal_positive", "harmonic_horizontal_negative",
         "(+1, 0)", "(-1, 0)"),

        ("harmonic_vertical_positive", "harmonic_vertical_negative",
         "(0, +1)", "(0, -1)"),

        ("harmonic_diagonal_p1_p1", "harmonic_diagonal_n1_n1",
         "(+1, +1)", "(-1, -1)"),

        ("harmonic_diagonal_p1_n1", "harmonic_diagonal_n1_p1",
         "(+1, -1)", "(-1, +1)"),
    ]

    if plot_orientation == "horizontal":
        fig, axes = plt.subplots(2, 4, figsize=(6, 3), constrained_layout=True)

        for c, (hpos, hneg, lpos, lneg) in enumerate(harmonic_pairs):
            for r, harmonic_name, label in [(0, hpos, lpos), (1, hneg, lneg)]:
                img = scat_da.sel(harmonic=harmonic_name).values
                axes[r, c].imshow(img, cmap="gray")
                axes[r, c].set_title(label, fontsize=9)
                axes[r, c].axis("off")

    elif plot_orientation == "vertical":
        fig, axes = plt.subplots(4, 2, figsize=(3, 6), constrained_layout=True)

        for r, (hpos, hneg, lpos, lneg) in enumerate(harmonic_pairs):
            for c, harmonic_name, label in [(0, hpos, lpos), (1, hneg, lneg)]:
                img = scat_da.sel(harmonic=harmonic_name).values
                axes[r, c].imshow(img, cmap="gray")
                axes[r, c].set_title(label, fontsize=9)
                axes[r, c].axis("off")

    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'")

    return fig


def draw_harmonic_blocks(ax, fft_data, ref_block_grid, HARMONICS):
    """Internal helper to draw FFT + rectangles + labels."""
    ax.imshow(np.log(np.abs(fft_data) + 1), cmap="gray")
    ax.axis("off")

    for hname, (top, bottom, left, right) in ref_block_grid.items():
        rect = Rectangle(
            (left, top),
            right - left,
            bottom - top,
            fill=False,
            edgecolor=HARMONICS[hname][1],
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(
            (left + right) // 2 - 50,
            (top + bottom) // 2 - 50,
            HARMONICS[hname][0],
            color=HARMONICS[hname][1],
            fontsize=10
        )


def plot_contrast(contrast, title=None, cmap='gray', figsize=(10, 8)):
    """
    Plot a single contrast image with a colorbar.

    Parameters
    ----------
    contrast : np.ndarray or xr.DataArray
        The contrast image to display.
    title : str, optional
        Title for the plot. Default is None.
    cmap : str, optional
        Matplotlib colormap name. Default is 'gray'.
    figsize : tuple, optional
        Figure size as (width, height) in inches. Default is (10, 8).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib Figure object.
    ax : matplotlib.axes.Axes
        The matplotlib Axes object.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if isinstance(contrast, xr.DataArray):
        im = ax.imshow(contrast.values, cmap=cmap)
    else:
        im = ax.imshow(contrast, cmap=cmap)
    
    if title:
        ax.set_title(title)
    
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    
    return fig, ax


def plot_multiple_contrasts(contrasts, titles=None, cmap='gray', figsize=(18, 6)):
    """
    Plot multiple contrast images side by side.

    Parameters
    ----------
    contrasts : list
        List of contrast arrays to display.
    titles : list, optional
        List of titles for each contrast image. Default is None.
    cmap : str, optional
        Matplotlib colormap name. Default is 'gray'.
    figsize : tuple, optional
        Figure size as (width, height) in inches. Default is (18, 6).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib Figure object.
    axes : list of matplotlib.axes.Axes
        List of the matplotlib Axes objects.
    """
    n = len(contrasts)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    if n == 1:
        axes = [axes]
    
    for i, contrast in enumerate(contrasts):
        if isinstance(contrast, xr.DataArray):
            im = axes[i].imshow(contrast.values, cmap=cmap)
        else:
            im = axes[i].imshow(contrast, cmap=cmap)
            
        if titles and i < len(titles):
            axes[i].set_title(titles[i])
            
        plt.colorbar(im, ax=axes[i])
    
    plt.tight_layout()
    
    return fig, axes


def compare_before_after(before, after, titles=None, cmap='gray', figsize=(18, 6)):
    """
    Compare two images (e.g., before and after processing) side by side
    and show their difference.

    Parameters
    ----------
    before : np.ndarray or xr.DataArray
        The "before" image.
    after : np.ndarray or xr.DataArray
        The "after" image.
    titles : list, optional
        List of titles [before_title, after_title, diff_title]. Default is None.
    cmap : str, optional
        Matplotlib colormap name. Default is 'gray'.
    figsize : tuple, optional
        Figure size as (width, height) in inches. Default is (18, 6).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib Figure object.
    axes : list of matplotlib.axes.Axes
        List of the matplotlib Axes objects.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Convert to numpy arrays if they are xarray DataArrays
    before_data = before.values if isinstance(before, xr.DataArray) else before
    after_data = after.values if isinstance(after, xr.DataArray) else after
    
    # Compute difference
    diff = after_data - before_data
    
    # Plot images
    im1 = axes[0].imshow(before_data, cmap=cmap)
    im2 = axes[1].imshow(after_data, cmap=cmap)
    im3 = axes[2].imshow(diff, cmap=cmap)
    
    # Set titles
    default_titles = ['Before', 'After', 'Difference']
    if titles is None:
        titles = default_titles
    elif len(titles) < 3:
        titles = titles + default_titles[len(titles):]
    
    for ax, title in zip(axes, titles):
        ax.set_title(title)
    
    # Add colorbars
    plt.colorbar(im1, ax=axes[0])
    plt.colorbar(im2, ax=axes[1])
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    
    return fig, axes
