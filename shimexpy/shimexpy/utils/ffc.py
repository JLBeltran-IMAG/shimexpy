import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from skimage.transform import rotate


def ffc(
    image: np.ndarray,
    dark: np.ndarray,
    bright: np.ndarray,
    crop: tuple[int, int, int, int] | None = None,
    angle: float = 0.0,
    allow_crop: bool = False
) -> np.ndarray:
    """
    Perform flat-field correction (FFC) on a single image.

    This function corrects the raw image for detector background and spatial intensity variations using dark-field and bright-field images. The corrected image is rescaled by the mean intensity of the dark-corrected bright-field image.

    Optional rotation and cropping can be applied after flat-field correction.

    Parameters
    ----------
    image : np.ndarray
        The two-dimensional raw image to correct.
    dark : np.ndarray
        A dark-field image or a stack of dark-field images. Three-dimensional inputs are averaged along the first axis.
    bright : np.ndarray
        A bright-field image or a stack of bright-field images. Three-dimensional inputs are averaged along the first axis.
    crop : tuple or None, optional
        The cropping boundaries `(y0, y1, x0, x1)` in pixels. Default is None.
    angle : float, optional
        The rotation angle in degrees applied after flat-field correction. Default is 0.0.
    allow_crop : bool, optional
        If True, cropping is applied using the specified `crop` boundaries. Default is False.

    Returns
    -------
    corrected : np.ndarray
        The flat-field corrected image in float32 format.

    Raises
    ------
    ValueError
        If the input image is not two-dimensional, or if the dark-field and bright-field inputs are neither two-dimensional images nor three-dimensional image stacks.

    Notes
    -----
    The flat-field correction is computed as

    $$
    I_{\\mathrm{FFC}} = \\frac{I-D}{B-D}\\,\\langle B-D\\rangle
    $$

    where $I$ is the raw image, $D$ is the dark-field image, and $B$ is the bright-field image.

    All arithmetic operations are performed in float32 precision to avoid unsigned integer underflow and overflow. Image stacks are averaged directly in float32 precision to avoid unnecessary memory allocation.

    Zero values in the dark-corrected bright-field image are replaced with one to avoid division by zero.

    The original input arrays are not modified.

    Examples
    --------
    ```py
    import numpy as np
    from shimexpy import ffc

    image = np.full((256, 256), 500, dtype=np.uint16)
    dark = np.full((256, 256), 100, dtype=np.uint16)
    bright = np.full((256, 256), 1000, dtype=np.uint16)

    corrected = ffc(image, dark, bright)
    ```
    """
    if image.shape != dark.shape or image.shape != bright.shape:
        raise ValueError("Image, dark-field and bright-field must have the same shape.")

    if dark.ndim == 3:
        dark = np.mean(dark, axis=0, dtype=np.float32)
    elif dark.ndim == 2:
        dark = dark.astype(np.float32, copy=False)
    else:
        raise ValueError("Dark-field input must be a 2D image or a 3D image stack.")

    if bright.ndim == 3:
        bright = np.mean(bright, axis=0, dtype=np.float32)
    elif bright.ndim == 2:
        bright = bright.astype(np.float32, copy=False)
    else:
        raise ValueError("Bright-field input must be a 2D image or a 3D image stack.")

    # Dark correction: (I - D)
    if image.ndim != 2:
        raise ValueError("Input image must be 2D.")

    img = image.astype(np.float32, copy=False)
    image_darked = img - dark

    # Bright correction: (I - D) / (F - D) * mean(F - D)
    bright_darked = bright - dark
    bright_darked[bright_darked == 0] = 1

    image_ffc_norm = image_darked / bright_darked * np.mean(bright_darked)

    # Optional rotation
    if angle != 0:
        image_ffc_norm = rotate(image_ffc_norm, angle, preserve_range=True)

    # Optional cropping
    if allow_crop and crop is not None:
        y0, y1, x0, x1 = crop
        image_ffc_norm = image_ffc_norm[y0:y1, x0:x1]

    return image_ffc_norm


class FFCQualityAssessment:
    """
    Assess the quality of flat-field correction (FFC).

    Compare a raw image with its flat-field corrected counterpart using
    global image statistics, averaged intensity profiles, non-uniformity
    maps, and visualization tools.

    Parameters
    ----------
    raw : np.ndarray
        The two-dimensional raw image before flat-field correction.
    ffc : np.ndarray
        The corresponding flat-field corrected image with the same shape.

    Attributes
    ----------
    raw : np.ndarray
        The raw image stored in float32 format.
    ffc : np.ndarray
        The corrected image stored in float32 format.
    h : int
        Image height in pixels.
    w : int
        Image width in pixels.

    Raises
    ------
    ValueError
        If the images have different shapes or their shape cannot be
        unpacked into two spatial dimensions.

    Notes
    -----
    Both images should represent the same spatial region and be spatially
    aligned. The input arrays are not modified.

    The metrics describe intensity variations rather than isolating
    detector artifacts from actual sample structures. For assessing
    flat-field uniformity, use images acquired without a sample.

    Examples
    --------
    ```py
    from shimexpy import FFCQualityAssessment, load_image

    raw = load_image("raw.tif")
    corrected = load_image("corrected.tif")

    assessment = FFCQualityAssessment(raw, corrected)

    stats = assessment.compute_stats_2d()
    fig_raw, fig_diagonal = assessment.plot_images()
    ```
    """

    def __init__(self, raw: np.ndarray, ffc: np.ndarray) -> None:
        if raw.shape != ffc.shape:
            raise ValueError("RAW and FFC images must have the same shape.")

        self.raw = raw.astype(np.float32)
        self.ffc = ffc.astype(np.float32)
        self.h, self.w = raw.shape


    def _slope(self, profile: np.ndarray) -> float:
        """
        Estimate the slope of a profile using a linear least-squares fit.

        Parameters
        ----------
        profile : np.ndarray
            One-dimensional intensity profile.

        Returns
        -------
        slope : float
            Fitted intensity slope per pixel.
        """
        x = np.arange(profile.size, dtype=np.float32)
        # slope of best-fit line via polyfit
        m, _ = np.polyfit(x, profile.astype(np.float32), 1)
        return float(m)

    # -------------------------------------------------------
    # 2D STATISTICS
    # -------------------------------------------------------
    def _compute_stats_2d(self) -> dict[str, float]:
        """
        Compute global intensity statistics for the raw and corrected images.

        Returns
        -------
        metrics : dict[str, float]
            Mean intensity, population standard deviation, peak-to-peak
            intensity range, relative non-uniformity, and percentage
            reductions in standard deviation and peak-to-peak range.

            The suffixes `_raw` and `_ffc` identify the corresponding image.

        Raises
        ------
        ZeroDivisionError
            If the raw image has zero standard deviation or zero intensity
            range.

        Notes
        -----
        Relative non-uniformity is defined as the standard deviation divided
        by the mean intensity. A zero mean yields a value of zero in this
        implementation.

        Percentage reduction is calculated relative to the raw image.
        Positive values indicate a reduction after flat-field correction.
        """
        raw = self.raw
        ffc = self.ffc

        metrics = {
            "mean_raw": float(np.mean(raw)),
            "mean_ffc": float(np.mean(ffc)),
            "std_raw": float(np.std(raw)),
            "std_ffc": float(np.std(ffc)),
            "ptp_raw": float(np.ptp(raw)),
            "ptp_ffc": float(np.ptp(ffc)),
        }
        metrics["std_reduction_%"] = 100 * (metrics["std_raw"] - metrics["std_ffc"]) / metrics["std_raw"]
        metrics["ptp_reduction_%"] = 100 * (metrics["ptp_raw"] - metrics["ptp_ffc"]) / metrics["ptp_raw"]
        metrics["nu_raw"] = metrics["std_raw"] / metrics["mean_raw"] if metrics["mean_raw"] != 0 else 0.0
        metrics["nu_ffc"] = metrics["std_ffc"] / metrics["mean_ffc"] if metrics["mean_ffc"] != 0 else 0.0

        return metrics


    def _compute_stats_1d(self) -> tuple[
        dict[str, np.ndarray], dict[str, float], dict[str, float]
    ]:
        """
        Compute statistical metrics for averaged intensity profiles.

        Returns
        -------
        profiles : dict[str, np.ndarray]
            The raw and corrected row-averaged and column-averaged profiles,
            as returned by `compute_profiles`.
        metrics_row : dict[str, float]
            Statistics for the row-averaged profiles along the x-axis.
        metrics_col : dict[str, float]
            Statistics for the column-averaged profiles along the y-axis.

        Notes
        -----
        The metrics include mean intensity, population standard deviation,
        peak-to-peak range, relative non-uniformity, signed and absolute
        linear slopes, and percentage reductions in standard deviation,
        peak-to-peak range, absolute slope, and relative non-uniformity.

        Slopes are obtained from a first-order polynomial fit to the profile.
        For percentage reductions, non-positive baseline denominators are
        replaced with one. A zero mean yields zero relative non-uniformity.

        See Also
        --------
        compute_profiles : Compute averaged intensity profiles.
        compute_stats_2d : Compute global image statistics.
        """
        profiles = self._compute_profiles()

        raw_row = profiles["row_raw"]
        ffc_row = profiles["row_ffc"]
        raw_col = profiles["col_raw"]
        ffc_col = profiles["col_ffc"]

        def _compute_1d_metrics(raw, ffc):
            mean_raw = float(np.mean(raw))
            mean_ffc = float(np.mean(ffc))

            std_raw = float(np.std(raw))
            std_ffc = float(np.std(ffc))

            ptp_raw = float(np.ptp(raw))
            ptp_ffc = float(np.ptp(ffc))

            raw_slope = self._slope(raw)
            ffc_slope = self._slope(ffc)

            metrics = {
                "mean_raw": mean_raw,
                "mean_ffc": mean_ffc,
                "std_raw": std_raw,
                "std_ffc": std_ffc,
                "ptp_raw": ptp_raw,
                "ptp_ffc": ptp_ffc,
                "nu_raw": std_raw / mean_raw if mean_raw != 0 else 0.0,
                "nu_ffc": std_ffc / mean_ffc if mean_ffc != 0 else 0.0,
                "slope_raw": raw_slope,
                "slope_ffc": ffc_slope,
                "abs_slope_raw": abs(raw_slope),
                "abs_slope_ffc": abs(ffc_slope),
            }

            metrics["std_reduction_%"] = (
                100.0 * (std_raw - std_ffc) / (std_raw if std_raw > 0 else 1.0)
            )

            metrics["ptp_reduction_%"] = (
                100.0 * (ptp_raw - ptp_ffc) / (ptp_raw if ptp_raw > 0 else 1.0)
            )

            metrics["slope_reduction_%"] = (
                100.0
                * (abs(raw_slope) - abs(ffc_slope))
                / (abs(raw_slope) if abs(raw_slope) > 0 else 1.0)
            )

            metrics["nu_reduction_%"] = (
                100.0
                * (metrics["nu_raw"] - metrics["nu_ffc"])
                / (metrics["nu_raw"] if metrics["nu_raw"] > 0 else 1.0)
            )

            return metrics

        metrics_row = _compute_1d_metrics(raw_row, ffc_row)
        metrics_col = _compute_1d_metrics(raw_col, ffc_col)

        return profiles, metrics_row, metrics_col


    # -------------------------------------------------------
    # AVERAGED PROFILES (1D)
    # -------------------------------------------------------
    def _compute_profiles(self) -> dict[str, np.ndarray]:
        """
        Compute row-averaged and column-averaged intensity profiles.

        Returns
        -------
        profiles : dict[str, np.ndarray]
            A dictionary containing the following profiles:

            - `row_raw`: raw image averaged over rows (axis 0).
            - `row_ffc`: corrected image averaged over rows (axis 0).
            - `col_raw`: raw image averaged over columns (axis 1).
            - `col_ffc`: corrected image averaged over columns (axis 1).

        Notes
        -----
        Row-averaged profiles have one value per column (x-axis), while
        column-averaged profiles have one value per row (y-axis).
        """
        profile_row_raw = self.raw.mean(axis=0)
        profile_row_ffc = self.ffc.mean(axis=0)

        profile_col_raw = self.raw.mean(axis=1)
        profile_col_ffc = self.ffc.mean(axis=1)

        return {
            "row_raw": profile_row_raw,
            "row_ffc": profile_row_ffc,
            "col_raw": profile_col_raw,
            "col_ffc": profile_col_ffc,
        }


    def _non_uniformity_map(self, mode: str = "relative") -> tuple[np.ndarray, np.ndarray]:
        """
        Compute spatial non-uniformity maps for the raw and corrected images.

        Parameters
        ----------
        mode : str, optional
            Normalization method. Supported options are "relative" and "zscore".
            Default is "relative".

        Returns
        -------
        nu_raw : np.ndarray
            Non-uniformity map of the raw image.
        nu_ffc : np.ndarray
            Non-uniformity map of the corrected image.

        Raises
        ------
        ValueError
            If the specified normalization mode is not supported.

        Notes
        -----
        For "relative", the map is computed as

        $$
        N = \\frac{I-\\mu}{\\mu}
        $$

        For "zscore", the map is computed as

        $$
        N = \\frac{I-\\mu}{\\sigma}
        $$

        where $I$ is the image, $\\mu$ is its mean intensity, and
        $\\sigma$ is its population standard deviation.

        A zero denominator is replaced with one to avoid division by zero.
        """
        def _nu(img):
            mu = float(np.mean(img))
            if mode == "relative":
                return (img - mu) / (mu if mu != 0 else 1.0)
            elif mode == "zscore":
                sigma = float(np.std(img))
                return (img - mu) / (sigma if sigma != 0 else 1.0)
            else:
                raise ValueError("mode must be 'relative' or 'zscore'")

        return _nu(self.raw), _nu(self.ffc)

    # -------------------------------------------------------
    # PLOTS
    # -------------------------------------------------------
    def _plot_profiles(self) -> tuple[Figure, Figure]:
        """
        Plot the averaged intensity profiles of the raw and corrected images.

        Returns
        -------
        fig_row : matplotlib.figure.Figure
            Figure comparing the row-averaged profiles along the x-axis.
        fig_col : matplotlib.figure.Figure
            Figure comparing the column-averaged profiles along the y-axis.

        See Also
        --------
        compute_stats_1d : Compute the corresponding profile statistics.
        """
        profiles, statistics_row, statistics_col = self._compute_stats_1d()

        def _set_axes(ax, title, raw_line, ffc_line, statistics):
            ax.plot(raw_line, label="RAW", alpha=0.6)
            ax.plot(ffc_line, label="FFC", alpha=0.6)
            ax.set_title(title)
            ax.legend()
            ax.grid(alpha=0.2)

            # text = (
            #     # f"Std raw: {statistics['std_raw']:.2f}\n"
            #     # f"Std FFC: {statistics['std_ffc']:.2f}\n"
            #     f"Std Reduction: {statistics['std_reduction_%']:.1f}%"
            #     # f"PTP raw: {statistics['ptp_raw']:.1f}\n"
            #     # f"PTP FFC: {statistics['ptp_ffc']:.1f}"
            # )
            # ax.text(
            #     0.5,
            #     0.3,
            #     text,
            #     transform=ax.transAxes,
            #     fontsize=9,
            #     bbox=dict(facecolor="white", alpha=0.6)
            # )

        # Row profile
        fig_row, ax1 = plt.subplots(figsize=(4, 3))
        _set_axes(
            ax1,
            "Row-Averaged Profile",
            profiles["row_raw"],
            profiles["row_ffc"],
            statistics_row
        )

        # Column profile
        fig_col, ax2 = plt.subplots(figsize=(4, 3))
        _set_axes(
            ax2,
            "Column-Averaged Profile",
            profiles["col_raw"],
            profiles["col_ffc"],
            statistics_col
        )

        fig_row.tight_layout()
        fig_col.tight_layout()

        return fig_row, fig_col


    def _plot_images(self) -> tuple[Figure, Figure]:
        # statistics = self.compute_stats_2d()

        """
        Plot the raw image, corrected image, and their difference.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the raw image, corrected image, and signed
            difference (RAW - FFC), with diagonal sampling lines overlaid.
        fig_profile : matplotlib.figure.Figure
            Figure comparing the corresponding diagonal intensity profiles.

        Notes
        -----
        The diagonal profiles are sampled from the upper-left to the
        lower-right corner using bilinear interpolation and a transverse
        averaging width of three pixels.

        The two intensity images use independently determined display
        limits.
        """
        def get_diagonal_profile(img, linewidth=3):
            from skimage.measure import profile_line
            from matplotlib.lines import Line2D
            h, w = img.shape

            # Esquina superior izquierda → inferior derecha
            src = (0, 0)
            dst = (h-1, w-1)

            profile = profile_line(
                img,
                src,
                dst,
                linewidth=linewidth,   # promedio transversal
                order=1,               # interpolación bilinear
                mode='reflect'
            )
            line = Line2D([0, w-1], [0, h-1], color='red', linewidth=1)

            return profile, line

        fig_profile, ax_profile = plt.subplots(figsize=(6, 4))

        diff = self.raw - self.ffc
        raw_profile, raw_line = get_diagonal_profile(self.raw)
        ffc_profile, ffc_line = get_diagonal_profile(self.ffc)
        diff_profile, diff_line = get_diagonal_profile(diff)

        ax_profile.plot(raw_profile, label="RAW", alpha=0.6)
        ax_profile.plot(ffc_profile, label="FFC", alpha=0.6)
        ax_profile.plot(diff_profile, label="RAW - FFC", alpha=0.6)
        ax_profile.set_title("Diagonal Profile")
        ax_profile.legend()
        ax_profile.grid(alpha=0.2)


        fig, axes = plt.subplots(1, 3, figsize=(8, 4))

        axes[0].imshow(self.raw, cmap="gray")
        axes[0].set_title("RAW")
        axes[0].axis("off")
        axes[0].add_line(raw_line)

        axes[1].imshow(self.ffc, cmap="gray")
        axes[1].set_title("FFC")
        axes[1].axis("off")
        axes[1].add_line(ffc_line)

        axes[2].imshow(diff, cmap="bwr")
        axes[2].set_title("RAW - FFC")
        axes[2].axis("off")
        axes[2].add_line(diff_line)

        # text = (
        #     # f"Std Difference: {diff.std():.2f}\n"
        #     f"Std Reduction: {statistics['std_reduction_%']:.1f}%"
        #     # f"Ptp Reduction: {statistics['ptp_reduction_%']:.1f}%"
        # )
        # axes[2].text(
        #     0.02,
        #     0.04,
        #     text,
        #     transform=axes[2].transAxes,
        #     fontsize=9,
        #     bbox=dict(facecolor="white", alpha=0.6)
        # )

        fig.tight_layout()
        fig_profile.tight_layout()
        return fig, fig_profile


    def _plot_histograms(
        self,
        bins: int = 200,
        density: bool = False,
        logy: bool = False,
        use_percentile: bool = True,
        p_low: float = 0.5,
        p_high: float = 99.5
    ) -> Figure:
        """
        Compare intensity distributions before and after flat-field correction.

        Parameters
        ----------
        bins : int, optional
            Number of histogram bins. Default is 200.
        density : bool, optional
            If True, plot probability densities instead of pixel counts.
            Default is False.
        logy : bool, optional
            If True, use a logarithmic vertical axis. Default is False.
        use_percentile : bool, optional
            If True, determine the shared histogram range from percentiles
            of the combined pixel values. Otherwise, use the full combined
            intensity range. Default is True.
        p_low : float, optional
            Lower percentile of the shared histogram range. Default is 0.5.
        p_high : float, optional
            Upper percentile of the shared histogram range. Default is 99.5.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing the overlaid intensity histograms.

        Notes
        -----
        Both histograms use the same intensity range and bin edges.
        Pixel values outside the selected histogram range are excluded.
        """
        raw = self.raw.ravel()
        ffc = self.ffc.ravel()

        # --- Determine histogram range ---
        if use_percentile:
            combined = np.hstack((raw, ffc))
            vmin, vmax = np.percentile(combined, [p_low, p_high])
        else:
            vmin = min(raw.min(), ffc.min())
            vmax = max(raw.max(), ffc.max())

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.hist(raw, bins=bins, range=(vmin, vmax), alpha=0.5, label="RAW", density=density) # type: ignore
        ax.hist(ffc, bins=bins, range=(vmin, vmax), alpha=0.5, label="FFC", density=density) # type: ignore

        if logy:
            ax.set_yscale("log")

        ax.set_xlim(vmin, vmax) # type: ignore
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Density" if density else "Counts")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()
        return fig


    def _plot_non_uniformity_maps(self, mode: str = "relative") -> Figure:
        """
        Plot non-uniformity maps before and after flat-field correction.

        Parameters
        ----------
        mode : str, optional
            Normalization method, either "relative" or "zscore".
            Default is "relative".

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure containing both non-uniformity maps.

        Notes
        -----
        Both maps use a shared symmetric intensity scale centered at zero
        to facilitate direct visual comparison.

        See Also
        --------
        non_uniformity_map : Compute the non-uniformity maps.
        """
        nu_raw, nu_ffc = self._non_uniformity_map(mode=mode)
        vmax = max(np.abs(nu_raw).max(), np.abs(nu_ffc).max())

        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        axes[0].imshow(nu_raw, cmap="bwr", vmin=-vmax, vmax=vmax)
        axes[0].set_title(f"NU map RAW ({mode})")
        axes[0].axis("off")

        axes[1].imshow(nu_ffc, cmap="bwr", vmin=-vmax, vmax=vmax)
        axes[1].set_title(f"NU map FFC ({mode})")
        axes[1].axis("off")

        plt.tight_layout()
        return fig

    # -------------------------------------------------------
    # FULL REPORT
    # -------------------------------------------------------
    def report(self) -> dict:
        """
        Collect the one-dimensional and two-dimensional assessment results.

        Returns
        -------
        report : dict
            A dictionary containing:

            - `1D_stats`: profiles, row metrics, and column metrics.
            - `2D_stats`: global intensity statistics.

        Notes
        -----
        The report contains numerical results only. No figures are generated.

        See Also
        --------
        compute_stats_1d : Compute averaged profile statistics.
        compute_stats_2d : Compute global image statistics.
        """
        return {
            "1D_stats": self._compute_stats_1d(),
            "2D_stats": self._compute_stats_2d(),
        }


