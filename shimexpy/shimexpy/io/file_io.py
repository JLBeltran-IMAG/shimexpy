"""
The io submodule provides utilities for loading and saving data used in Spatial Harmonic Imaging (SHI). It currently supports TIFF images and spatial harmonic block grids stored in JSON format, ensuring compatibility with external image processing tools and facilitating the reuse of reconstruction parameters across SHI workflows.
"""

import numpy as np
import xarray as xr
from pathlib import Path
import tifffile as ti
import json
import pickle


def load_image(file_path: str | Path) -> np.ndarray:
    """
    Load an image from a supported file format.

    This function reads an image file and returns its numerical data as a NumPy array. Currently, TIFF images are supported.

    Parameters
    ----------
    file_path : str or Path
        Path to the image file to load. Supported file extensions are `.tif` and `.tiff`.

    Returns
    -------
    image : np.ndarray
        The loaded image array, preserving its stored numerical data type.

    Raises
    ------
    ValueError
        If the file format is not supported.
    FileNotFoundError
        If the specified file does not exist.

    Notes
    -----
    Image data are returned without intensity normalization, numerical type conversion, or image preprocessing. Image metadata are not explicitly returned.

    Examples
    --------
    ```py
    from shimexpy import load_image

    image = load_image("reference.tiff")

    print(image.shape)
    print(image.dtype)
    ```
    """
    file_path = Path(file_path)
    if file_path.suffix.lower() in ['.tif', '.tiff']:
        return ti.imread(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def save_image(file_path: str | Path, image: np.ndarray | xr.DataArray) -> None:
    """
    Save an image to a supported file format.

    This function saves a NumPy array or xarray DataArray as an ImageJ-compatible TIFF image. The image data are converted to `np.float32` before saving.

    Parameters
    ----------
    file_path : str or Path
        Path where the image will be saved. Supported file extensions are `.tif` and `.tiff`.
    image : np.ndarray or xr.DataArray
        The image to save. If an xarray DataArray is provided, its numerical data are extracted before saving.

    Raises
    ------
    ValueError
        If the file format is not supported.

    Notes
    -----
    Parent directories are automatically created if they do not exist.

    Images are saved without intensity normalization. When an xarray DataArray is provided, its coordinates and attributes are not preserved.

    Examples
    --------
    ```py
    import numpy as np
    from shimexpy import save_image

    image = np.random.rand(256, 256).astype(np.float32)

    save_image("output/image.tiff", image)
    ```
    """
    file_path = Path(file_path)

    # Convert xarray to numpy if needed
    if isinstance(image, xr.DataArray):
        image = image.values

    # Create parent directories if they don't exist
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.suffix.lower() in ['.tif', '.tiff']:
        ti.imwrite(file_path, image.astype(np.float32), imagej=True)
    else:
        raise ValueError(f"Unsupported file format for saving: {file_path.suffix}")


def load_block_grid(file_path: str | Path) -> dict:
    """
    Load a spatial harmonic block grid from a JSON file.

    Parameters
    ----------
    file_path : str or Path
        Path to the JSON file containing the spatial harmonic extraction
        window boundaries.

    Returns
    -------
    block_grid : dict
        A dictionary mapping spatial harmonic labels to their corresponding
        extraction window boundaries `[top, bottom, left, right]`.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    json.JSONDecodeError
        If the file contains invalid JSON data.

    See Also
    --------
    save_block_grid : Save a spatial harmonic block grid to a JSON file.

    Examples
    --------
    ```py
    from shimexpy import load_block_grid

    blocks = load_block_grid("output/block_grid.json")
    ```
    """
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_block_grid(file_path: str | Path, block_grid: dict) -> None:
    """
    Save a spatial harmonic block grid to a JSON file.

    This function stores the extraction window boundaries associated with each spatial harmonic for subsequent reuse in SHI contrast reconstruction.

    Parameters
    ----------
    file_path : str or Path
        Path where the JSON file will be saved.
    block_grid : dict
        A dictionary mapping spatial harmonic labels to their corresponding extraction window boundaries `[top, bottom, left, right]`.

    Notes
    -----
    NumPy integers are converted to native Python integers to ensure compatibility with JSON serialization.

    Parent directories are automatically created if they do not exist.

    Examples
    --------
    ```py
    from shimexpy import save_block_grid

    blocks = {
        "harmonic_00": [102, 154, 102, 154],
        "harmonic_horizontal_positive": [102, 154, 153, 205]
    }

    save_block_grid("output/block_grid.json", blocks)
    ```
    """
    file_path = Path(file_path)

    serializable_grid = {
        key: [int(v) for v in value]
        for key, value in block_grid.items()
    }

    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(serializable_grid, f, indent=2)


def _save_results(results, file_path):
    """
    Save analysis results to a pickle file.
    
    Parameters
    ----------
    results : object
        The results to save (can be any pickle-serializable object).
    file_path : str or Path
        Path where the pickle file will be saved.
    """
    file_path = Path(file_path)

    # Create parent directories if they don't exist
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'wb') as f:
        pickle.dump(results, f)


def _load_results(file_path):
    """
    Load analysis results from a pickle file.
    
    Parameters
    ----------
    file_path : str or Path
        Path to the pickle file to load.
        
    Returns
    -------
    object
        The loaded results object.
    """
    file_path = Path(file_path)
    with open(file_path, 'rb') as f:
        return pickle.load(f)

