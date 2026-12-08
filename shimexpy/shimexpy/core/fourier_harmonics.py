"""
Core module for spatial harmonics transformations.

Mejorar la documentacion
"""

# Scientific imports
import numpy as np
import xarray as xr
import math
from dataclasses import dataclass


try:
    import cupy as cp
    import cupyx.scipy.fft as cufft
    _USE_CUDA = cp.is_available()
except Exception:
    _USE_CUDA = False


@dataclass
class FFTResult:
    kx: np.ndarray | None
    ky: np.ndarray | None
    fft: np.ndarray


def _shi_fft_gpu(
    image: np.ndarray,
    projected_grid: float | None = None,
    logspect: bool = False
) -> FFTResult:
    """
    Fast Fourier Transform calculation using GPU acceleration via CuPy.
    This function performs a 2D FFT on an input image using GPU acceleration through CuPy and cuFFT.
    The process involves transferring data to GPU, computing FFT, optional log-spectrum calculation,
    and transferring results back to CPU.

    Parameters
    ----------
    image : np.ndarray
        Input 2D image array to transform
    projected_grid : float, optional
        Grid spacing for frequency axis calculation. If None, frequency axes are not computed
    logspect : bool, default=False
        If True, computes log10(1 + abs(FFT)) of the spectrum on GPU

    Returns
    -------
    FFTResult
        Named tuple containing:
        - kx: Frequency axis for x dimension (None if projected_grid not provided)
        - ky: Frequency axis for y dimension (None if projected_grid not provided) 
        - img_fft: 2D array with FFT results

    Notes
    -----
    The function uses CuPy's FFT implementation which internally uses NVIDIA's cuFFT library.
    The computation is done on GPU for improved performance compared to CPU implementations.
    """
    # 1) Transfer image to GPU (CuPy)
    img_gpu = cp.asarray(image, dtype=cp.float32, order="C") # type: ignore

    # 2) Compute the 2D FFT and shift the zero frequency component to the center
    fft_gpu = cufft.fft2(img_gpu, norm="ortho") # type: ignore
    fft_gpu = cufft.fftshift(fft_gpu) # type: ignore

    # 3) Log-spectrum
    if logspect:
        # esto se ejecuta de forma paralela en la GPU
        fft_gpu = cp.log10(1 + cp.abs(fft_gpu)) # type: ignore

    # 4) Transfer the FFT result back to CPU
    img_fft = cp.asnumpy(fft_gpu) # type: ignore

    # 5) If a projected grid is specified, compute the spatial frequency axes
    if projected_grid is not None:
        h, w = image.shape
        kx = np.fft.fftfreq(w, d=1 / projected_grid)
        ky = np.fft.fftfreq(h, d=1 / projected_grid)
        return FFTResult(kx, ky, img_fft)

    return FFTResult(None, None, img_fft)


def _shi_fft_cpu(
    image: np.ndarray,
    projected_grid: float | None = None,
    logspect: bool = False
) -> FFTResult:
    """
    Computes the 2D Fast Fourier Transform (FFT) of an input image and returns either the linear
    or logarithmic spectrum. If a projected grid period is provided, the corresponding spatial
    frequency axes are also returned.

    Parameters
    ----------
    image : np.ndarray
        A 2D array representing the input image. Must be a real-valued array.
    
    projected_grid : float or None, optional
        The projected grid period (in real-space units) used to compute the spatial frequency axes.
        If None, only the transformed image is returned. Default is None.
    
    logspect : bool, optional
        If True, returns the logarithmic amplitude spectrum: log10(1 + |FFT|).
        If False, returns the complex FFT result directly. Default is False.

    Returns
    -------
    fft_image : np.ndarray
        If `projected_grid` is None, returns either the raw FFT result or its log spectrum,
        depending on the value of `logspect`.

    wavevector_kx, wavevector_ky, fft_image : tuple of np.ndarray
        If `projected_grid` is specified, returns the spatial frequencies in the x and y directions,
        along with the FFT result (or its log spectrum).

    Notes
    -----
    The FFT result is centered with `np.fft.fftshift`.
    The log spectrum is computed as `log10(1 + abs(FFT))` to avoid issues with log(0).
    The spatial frequency axes are computed using `np.fft.fftfreq` with spacing `1 / projected_grid`.
    The image is internally cast to `np.float32` before applying the FFT.
    Use projected_grid to limit the harmonics for reference images
    """
    # Check if the input image is a 2D array
    if image.ndim != 2:
        raise ValueError("Input image must be 2D.")

    # Image height and width
    img_height, img_width = image.shape

    # Calculate Fourier transform
    img_fft = np.fft.fftshift(np.fft.fft2(image.astype(np.float32), norm="ortho"))

    # If logspect is True, we compute the logarithmic spectrum
    if logspect:
        # Compute the logarithmic spectrum
        img_fft = np.log10(1 + np.abs(img_fft))

    # If a projected grid is specified, we will use it to limit the harmonics
    # This is only useful for reference images
    if projected_grid:
        # Spatial frequencies (Fourier space) for limiting the selected harmonics
        kx = np.fft.fftfreq(img_width, d=1 / projected_grid)
        ky = np.fft.fftfreq(img_height, d=1 / projected_grid)
    
        return FFTResult(kx, ky, img_fft)
    
    return FFTResult(None, None, img_fft)


def shi_fft(
    image: np.ndarray,
    projected_grid: float | None = None,
    logspect: bool = False
) -> FFTResult:
    """
    Compute the two-dimensional Fourier transform of a Spatial Harmonic Imaging (SHI) image.

    This function automatically selects the CPU or GPU backend to compute
    the orthonormal 2D Fast Fourier Transform (FFT). The zero-frequency
    component is shifted to the center of the Fourier spectrum.

    When GPU acceleration is enabled, the computation is performed using
    CuPy and NVIDIA's cuFFT library. Otherwise, NumPy is used.

    Parameters
    ----------
    image : np.ndarray
        The two-dimensional input image to transform.
    projected_grid : float, optional
        The projected grid period used to compute the spatial frequency axes.
        If None, the frequency axes are not computed. Default is None.
    logspect : bool, optional
        If True, returns the logarithmic amplitude spectrum computed as
        `log10(1 + abs(FFT))`. Otherwise, returns the complex Fourier
        transform. Default is False.

    Returns
    -------
    result : FFTResult
        A named tuple containing:

        - `kx`: Spatial frequency axis along the x direction.
        - `ky`: Spatial frequency axis along the y direction.
        - `fft`: The centered Fourier transform or its logarithmic amplitude
          spectrum, depending on `logspect`.

        Both frequency axes are None if `projected_grid` is not specified.

    Notes
    -----
    The input image is internally cast to `np.float32` before computing
    the Fourier transform. Regardless of the selected computational backend,
    the results are returned as NumPy arrays.

    The frequency axes are computed using `np.fft.fftfreq` with a spacing
    of `1 / projected_grid` and are returned without frequency shifting.

    Examples
    --------
    Generate a synthetic SHI image and compute its logarithmic Fourier spectrum.

    ```py
    import numpy as np
    import matplotlib.pyplot as plt
    from shimexpy import shi_fft

    Nx, Ny = 256, 256
    period = 5
    radius = 100
    mod_depth = 1.0
    object_absorption = 0.5

    y, x = np.indices((Ny, Nx), dtype=np.float32)

    grid = 1 - mod_depth * (
        (1 + np.cos(2 * np.pi * x / period)) *
        (1 + np.cos(2 * np.pi * y / period)) / 4
    )

    circle = (x - Nx//2)**2 + (y - Ny//2)**2 <= radius**2
    image = grid * (1 - object_absorption * circle)

    result = shi_fft(image, period, logspect=True)

    plt.imshow(result.fft, cmap="inferno")
    plt.show()
    ```
    """
    if _USE_CUDA:
        return _shi_fft_gpu(image, projected_grid, logspect)
    else:
        return _shi_fft_cpu(image, projected_grid, logspect)


def _zero_fft_region(
    array2d: np.ndarray,
    top: float | np.integer,
    bottom: float | np.integer,
    left: float | np.integer,
    right: float | np.integer
) -> np.ndarray:
    """
    Sets a specific rectangular region of a 2D complex array to zero.

    This function is useful for filtering out certain frequency components
    in the Fourier domain of an image.

    Parameters
    ----------
    array2d : np.ndarray
        A 2D NumPy array representing the Fourier transform of an image.
        It must be a complex-valued array.
    top : int
        The starting row index of the region to be zeroed.
    bottom : int
        The ending row index of the region to be zeroed (exclusive).
    left : int
        The starting column index of the region to be zeroed.
    right : int
        The ending column index of the region to be zeroed (exclusive).

    Returns
    -------
    np.ndarray
        The modified 2D array with the specified region set to zero.
    """
    array2d[top:bottom, left:right] = np.complex128(0)
    return array2d


def _extracting_harmonic(
    fourier_transform: np.ndarray,
    ky_band_limit: np.integer,
    kx_band_limit: np.integer
) -> tuple[int, int, int, int, np.intp, np.intp]:
    """
    Extracts a rectangular region around the maximum harmonic component in a Fourier transform.

    This function locates the point with the highest magnitude in the Fourier transform and
    defines a rectangular region centered on that point, using the provided vertical and
    horizontal band limits.

    Parameters
    ----------
    fourier_transform : np.ndarray
        A 2D NumPy array representing the Fourier transform of an image (complex values).
    ky_band_limit : int
        The vertical band limit (number of rows) to extract around the maximum component.
    kx_band_limit : int
        The horizontal band limit (number of columns) to extract around the maximum component.

    Returns
    -------
    tuple
        A tuple containing:
            top_limit (int): The top boundary of the extracted region.
            bottom_limit (int): The bottom boundary of the extracted region.
            left_limit (int): The left boundary of the extracted region.
            right_limit (int): The right boundary of the extracted region.
            max_row_index (int): The row index of the maximum magnitude component.
            max_col_index (int): The column index of the maximum magnitude component.
    """
    # Compute the absolute value of the Fourier transform to find the magnitude
    # This is necessary to locate the maximum component in the Fourier domain.
    abs_fft = np.abs(fourier_transform)

    # Find the index of the maximum magnitude in the Fourier transform
    max_row_index, max_col_index = np.unravel_index(np.argmax(abs_fft), abs_fft.shape)

    # Calculate boundaries and ensure they stay within the array dimensions
    top_limit = max(0, max_row_index - ky_band_limit)
    bottom_limit = min(fourier_transform.shape[0], max_row_index + ky_band_limit)
    left_limit = max(0, max_col_index - kx_band_limit)
    right_limit = min(fourier_transform.shape[1], max_col_index + kx_band_limit)

    return top_limit, bottom_limit, left_limit, right_limit, max_row_index, max_col_index


def _identifying_harmonics_x1y1_higher_orders(x, y):
    """
    Identifies the harmonic diagonal based on the signs of x and y.

    Parameters:
    -----------
    x : numeric
        The x-coordinate.
    y : numeric
        The y-coordinate.

    Returns:
    --------
    str
        A string representing the harmonic diagonal:
          - "harmonic_diagonal_p1_p1" if x > 0 and y > 0.
          - "harmonic_diagonal_n1_p1" if x < 0 and y > 0.
          - "harmonic_diagonal_n1_n1" if x < 0 and y < 0.
          - "harmonic_diagonal_p1_n1" if x > 0 and y < 0.

    Raises:
    -------
    ValueError:
        If either x or y is zero, as the harmonic diagonal is undefined in that case.
    """
    if x == 0 and y == 0:
        raise ValueError("Invalid input: x and y must be non-zero to determine a harmonic diagonal.")

    if x > 0 and y > 0:
        return "harmonic_diagonal_p1_p1"
    elif x < 0 and y > 0:
        return "harmonic_diagonal_n1_p1"
    elif x < 0 and y < 0:
        return "harmonic_diagonal_n1_n1"
    elif x > 0 and y < 0:
        return "harmonic_diagonal_p1_n1"


def _identifying_harmonic(
    main_harmonic_height: np.integer,
    main_harmonic_width: np.integer,
    harmonic_height: np.integer,
    harmonic_width: np.integer,
    angle_threshold: float = 15
):
    """
    Identifies the type of harmonic based on its position relative to a main harmonic.

    This function determines whether a harmonic peak is vertical, horizontal, or of a higher
    order by comparing its position to a main harmonic's position and analyzing the deviation angle.
    The angle_threshold parameter sets the threshold (in degrees) to determine if the deviation
    is predominantly vertical or horizontal.

    Parameters
    ----------
    main_harmonic_height : np.integer (integer)
        The y-coordinate of the main harmonic peak.
    main_harmonic_width : np.integer (integer)
        The x-coordinate of the main harmonic peak.
    harmonic_height : np.integer (integer)
        The y-coordinate of the harmonic peak being analyzed.
    harmonic_width : np.integer (integer)
        The x-coordinate of the harmonic peak being analyzed.
    angle_threshold : float, optional
        The threshold angle (in degrees) used to decide if a harmonic is primarily vertical or horizontal.
        Default is 15.

    Returns
    -------
    str
        The type of harmonic identified:
          - "harmonic_vertical_positive": Vertical harmonic above the main peak.
          - "harmonic_vertical_negative": Vertical harmonic below the main peak.
          - "harmonic_horizontal_positive": Horizontal harmonic to the right of the main peak.
          - "harmonic_horizontal_negative": Horizontal harmonic to the left of the main peak.
          - In other cases, the result of _identifying_harmonics_x1y1_higher_orders(dx, dy).

    Notes
    -----
    If the deviation angle exceeds the angle_threshold, the function delegates the analysis to
    _identifying_harmonics_x1y1_higher_orders(), which is assumed to handle higher order cases.

    For info about type np.integer, read Nupy docs
    """
    # Calculate differences between the harmonic and the main harmonic coordinates.
    dy = harmonic_height - main_harmonic_height
    dx = harmonic_width - main_harmonic_width
    abs_dy = abs(dy)
    abs_dx = abs(dx)

    # Case: Dominant vertical deviation.
    if abs_dy > abs_dx:
        # Calculate the deviation angle with respect to the vertical axis.
        deviation_angle = math.degrees(math.atan2(abs_dx, abs_dy))
        if deviation_angle < angle_threshold:
            return "harmonic_vertical_positive" if dy > 0 else "harmonic_vertical_negative"
        else:
            return _identifying_harmonics_x1y1_higher_orders(dx, dy)

    # Case: Dominant horizontal deviation.
    elif abs_dx > abs_dy:
        # Calculate the deviation angle with respect to the horizontal axis.
        deviation_angle = math.degrees(math.atan2(abs_dy, abs_dx))
        if deviation_angle < angle_threshold:
            return "harmonic_horizontal_positive" if dx > 0 else "harmonic_horizontal_negative"
        else:
            return _identifying_harmonics_x1y1_higher_orders(dx, dy)

    # Case: When vertical and horizontal deviations are equal.
    else:
        return _identifying_harmonics_x1y1_higher_orders(dx, dy)


def get_fourier_harmonics(
    fourier_transform: np.ndarray,
    ky: np.ndarray | None,
    kx: np.ndarray | None,
    reference: bool = False,
    reference_block_grid: dict | None = None,
    limit_band: float = 0.5
) -> tuple[xr.DataArray, dict[str, list[np.integer]]]:
    """
    Extract and label fourier harmonics from a two-dimensional Fourier spectrum.

    This function identifies and extracts the spatial harmonic components of a Spatial Harmonic Imaging (SHI) image, returning them as a structured xarray DataArray together with their corresponding extraction window boundaries.

    This function operates in two modes:

    - Reference mode (`reference=True`): Automatically locates, identifies, and extracts the zero-order and eight surrounding spatial harmonics. - Non-reference mode (`reference=False`): Extracts the spatial harmonics using previously determined reference window boundaries.

    Parameters
    ----------
    fourier_transform : np.ndarray
        The centered two-dimensional complex Fourier transform of the input image.
    ky : np.ndarray or None
        The vertical spatial frequency axis obtained from `shi_fft`. Required for automatic harmonic identification in reference mode.
    kx : np.ndarray or None
        The horizontal spatial frequency axis obtained from `shi_fft`. Required for automatic harmonic identification in reference mode.
    reference : bool, optional
        If True, automatically identifies and extracts the spatial harmonics from the Fourier spectrum when both frequency axes are provided. Otherwise, the harmonic regions are extracted using `reference_block_grid`. Default is False.
    reference_block_grid : dict or None, optional
        A dictionary containing the boundaries of the windows surrounding each spatial harmonic in the reference Fourier spectrum. These boundaries are reused to extract the corresponding harmonics from the sample image. Default is None.
    limit_band : float, optional
        The frequency-domain half-width of the harmonic extraction windows, expressed relative to the nominal fundamental spatial frequency. Default is 0.5. Only used in reference mode.

    Returns
    -------
    harmonics_da : xr.DataArray
        The extracted complex spatial harmonic components with dimensions `("harmonic", "ky", "kx")`.

        The coordinates are:

        - `harmonic`: The label associated with each spatial harmonic.
        - `ky`: Vertical indices within the extracted harmonic window.
        - `kx`: Horizontal indices within the extracted harmonic window.

    block_grid : dict
        A dictionary mapping each spatial harmonic label to its corresponding extraction window boundaries `[top, bottom, left, right]` in the original Fourier spectrum.

    Raises
    ------
    ValueError
        If automatic harmonic identification is not performed and `reference_block_grid` is not provided, or a detected harmonic cannot be identified.

    Notes
    -----
    The Fourier spectrum must be centered, while the spatial frequency axes must remain unshifted, as provided by `shi_fft`. The frequency axes are used to determine the size of the harmonic extraction windows rather than the absolute positions of the spatial harmonics.

    The reference window boundaries can be reused for multiple sample images acquired under the same experimental configuration.

    This function assumes a two-dimensional grid pattern compatible with the nine-harmonic SHI configuration.

    Examples
    --------
    Generate synthetic reference and sample images and extract their corresponding spatial harmonics.

    ```py
    import numpy as np
    import matplotlib.pyplot as plt
    from shimexpy import shi_fft, get_fourier_harmonics

    Nx, Ny = 256, 256
    period = 5
    radius = 100
    mod_depth = 1.0
    object_absorption = 0.5

    y, x = np.indices((Ny, Nx), dtype=np.float32)

    grid = 1 - mod_depth * (
        (1 + np.cos(2 * np.pi * x / period)) *
        (1 + np.cos(2 * np.pi * y / period)) / 4
    )

    circle = (x - Nx//2)**2 + (y - Ny//2)**2 <= radius**2
    image = grid * (1 - object_absorption * circle)

    ref_fft = shi_fft(grid, period)
    smp_fft = shi_fft(image)

    ref_harmonics, blocks = get_fourier_harmonics(
        ref_fft.fft, ref_fft.ky, ref_fft.kx, reference=True
    )

    smp_harmonics, _ = get_fourier_harmonics(
        smp_fft.fft, None, None, reference_block_grid=blocks
    )

    np.log1p(np.abs(smp_harmonics)).plot.imshow(
        col="harmonic", col_wrap=3, cmap="inferno", size=3
    )

    plt.show()
    ```
    """
    if reference and ky is not None and kx is not None:
        # Create a copy of the Fourier transform to avoid modifying the original.
        copy_of_fourier_transform = np.copy(fourier_transform)

        # Identify the main maximum harmonic (assumed to be near the center)
        abs_fft = np.abs(fourier_transform)
        max_index = np.argmax(abs_fft)
        main_max_h, main_max_w = np.unravel_index(max_index, abs_fft.shape)

        # Determine band limits based on the wavevector arrays.
        ky_band_limit = np.argmin(np.abs(ky - limit_band))
        kx_band_limit = np.argmin(np.abs(kx - limit_band))

        harmonics = []
        block_grid = {}

        # Extract the 0-order harmonic.
        top = main_max_h - ky_band_limit
        bottom = main_max_h + ky_band_limit
        left = main_max_w - kx_band_limit
        right = main_max_w + kx_band_limit

        harmonics.append(fourier_transform[top:bottom, left:right])
        label = "harmonic_00"
        block_grid[label] = [top, bottom, left, right]

        # Zero out the extracted region in the copy to avoid re-detection.
        _zero_fft_region(copy_of_fourier_transform, top, bottom, left, right)

        # Extract higher-order harmonics (by default, 4 additional harmonics).
        for i in range(8):
            top, bottom, left, right, harmonic_h, harmonic_w = _extracting_harmonic(
                copy_of_fourier_transform, ky_band_limit, kx_band_limit
            )

            harmonics.append(fourier_transform[top:bottom, left:right])
            label = _identifying_harmonic(main_max_h, main_max_w, harmonic_h, harmonic_w)

            # Save the limits of the extracted harmonic region.
            block_grid[label] = [top, bottom, left, right]

            _zero_fft_region(copy_of_fourier_transform, top, bottom, left, right)

        # Create a DataArray to hold the harmonics.
        da = xr.DataArray(
            harmonics,
            dims=["harmonic", "ky", "kx"],
            coords={
                "harmonic": list(block_grid.keys()),
                "ky": np.arange(bottom - top),
                "kx": np.arange(right - left)
            }
        )

        return da, block_grid

    else:
        harmonics = []
        top, bottom, left, right = 0, 0, 0, 0

        # Reconstruct harmonic regions using the stored limits.
        if reference_block_grid is None:
            raise ValueError("Reference block grid (parameter -> reference_block_grid)" \
            "must be provided when reference is False.")
        else:
            for label, limits in reference_block_grid.items():
                top, bottom, left, right = limits
                harmonics.append(fourier_transform[top:bottom, left:right])

        da = xr.DataArray(
            harmonics,
            dims=["harmonic", "ky", "kx"],
            coords={
                "harmonic": list(reference_block_grid.keys()),
                "ky": np.arange(bottom - top),
                "kx": np.arange(right - left)
            }
        )

        return da, reference_block_grid


def get_projected_period(
    ref_img: np.ndarray,
    projected_grid: float,
    limit_band: float = 0.5
) -> tuple[float, dict[str, tuple[float, float]]]:
    """
    Estimate the projected grid period from a reference image.

    This function identifies the zero-order and eight surrounding spatial harmonics (2D case) in the Fourier spectrum of a reference image. The detected harmonic positions are used to compute their corresponding carrier frequency vectors.

    The projected grid period is estimated by averaging the individual periods associated with the eight surrounding spatial harmonics. A correction factor of sqrt(2) is applied to the diagonal harmonics to account for their higher spatial frequency. The initial projected grid period is used only to define the harmonic exclusion windows during peak detection.

    Parameters
    ----------
    ref_img : np.ndarray
        The two-dimensional reference image containing the periodic grid pattern.
    projected_grid : float
        An initial estimate of the projected grid period in pixels, used to determine the size of the harmonic exclusion windows.
    limit_band : float, optional
        The frequency-domain half-width of the harmonic exclusion windows, expressed relative to the nominal fundamental spatial frequency. Default is 0.5.

    Returns
    -------
    projected_period : float
        The estimated projected grid period in pixels, obtained by averaging the periods associated with the eight surrounding spatial harmonics.
    carriers : dict[str, tuple[float, float]]
        A dictionary mapping spatial harmonic labels to their corresponding carrier frequency vectors `(kx, ky)`, expressed in cycles per pixel.

    Raises
    ------
    ValueError
        If the spatial frequency axes are unavailable, a spatial harmonic cannot be identified, or the eight surrounding spatial harmonics cannot be recovered.

    Notes
    -----
    The initial projected grid period does not determine the positions of the spatial harmonics, but only the size of the exclusion windows used during their detection.

    The accuracy of the estimated period is limited by the discrete frequency resolution of the Fourier transform. Subpixel peak localization is not performed.

    This function assumes a two-dimensional square and orthogonal grid pattern compatible with the nine-harmonic SHI configuration. In the future, it will be extended to handle other grid configurations.

    Examples
    --------
    Generate a synthetic reference image with a known grid period and estimate
    its projected period using an approximate initial value.

    ```py
    import numpy as np
    from shimexpy import get_projected_period

    Nx, Ny = 256, 256
    period = 5.0
    mod_depth = 1.0

    y, x = np.indices((Ny, Nx), dtype=np.float32)

    grid = 1 - mod_depth * (
        (1 + np.cos(2 * np.pi * x / period)) *
        (1 + np.cos(2 * np.pi * y / period)) / 4
    )

    estimated_period, carriers = get_projected_period(grid, 5.5)

    print(f"Real period: {period}")
    print(f"Estimated period: {estimated_period:.4f}")
    ```

    The estimated period is approximately 5.0196 pixels due to the discrete
    frequency resolution of the Fourier spectrum.
    """
    ref_FFT = shi_fft(ref_img, projected_grid)
    ref_fft = np.abs(ref_FFT.fft)
    kx, ky = ref_FFT.kx, ref_FFT.ky

    if kx is None or ky is None:
        raise ValueError("Frequency axes are required.")

    height, width = ref_fft.shape

    ky_band_limit = int(np.argmin(np.abs(ky - limit_band)))
    kx_band_limit = int(np.argmin(np.abs(kx - limit_band)))

    cy, cx = divmod(int(np.argmax(ref_fft)), width)

    carriers: dict[str, tuple[float, float]] = {}

    for i in range(9):
        iy, ix = divmod(int(np.argmax(ref_fft)), width)

        if i == 0:
            label = "harmonic_00"
        else:
            label = _identifying_harmonic(
                np.intp(cy), np.intp(cx), np.intp(iy), np.intp(ix)
            )

            if label is None:
                raise ValueError("Unable to identify spatial harmonic.")

        carriers[label] = ((ix - cx) / width, (iy - cy) / height)

        top = max(0, iy - ky_band_limit)
        bottom = min(height, iy + ky_band_limit)
        left = max(0, ix - kx_band_limit)
        right = min(width, ix + kx_band_limit)

        ref_fft[top:bottom, left:right] = 0

    periods = [
        (np.sqrt(2) if label.startswith("harmonic_diagonal_") else 1.0)
        / np.hypot(fx, fy)
        for label, (fx, fy) in carriers.items()
        if label != "harmonic_00"
    ]

    if len(periods) != 8:
        raise ValueError("Eight spatial harmonics could not be identified.")

    return float(np.mean(periods)), carriers



