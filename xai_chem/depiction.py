"""RDKit drawings with tight molecular bounds, independent of the training runtime."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from rdkit.Chem.Draw import rdMolDraw2D


def decode_png_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode RDKit PNG bytes into a matplotlib-ready array."""

    return plt.imread(BytesIO(image_bytes), format="png")


def compute_white_crop_box(
    image: np.ndarray,
    *,
    white_threshold: float = 0.995,
    pad_px: int = 2,
) -> tuple[int, int, int, int]:
    """Return crop bounds that remove near-white outer margins."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] < 3:
        return 0, int(array.shape[0]), 0, int(array.shape[1])

    non_white = np.any(array[..., :3] < float(white_threshold), axis=-1)
    if not np.any(non_white):
        return 0, int(array.shape[0]), 0, int(array.shape[1])

    rows = np.where(np.any(non_white, axis=1))[0]
    columns = np.where(np.any(non_white, axis=0))[0]
    pad = max(int(pad_px), 0)
    return (
        max(int(rows[0]) - pad, 0),
        min(int(rows[-1]) + pad + 1, array.shape[0]),
        max(int(columns[0]) - pad, 0),
        min(int(columns[-1]) + pad + 1, array.shape[1]),
    )


def decode_and_trim_png(
    image_bytes: bytes,
    *,
    white_threshold: float = 0.995,
    pad_px: int = 2,
) -> np.ndarray:
    """Decode PNG bytes and remove excess white margins."""

    image = decode_png_bytes(image_bytes)
    row_start, row_stop, column_start, column_stop = compute_white_crop_box(
        image,
        white_threshold=white_threshold,
        pad_px=pad_px,
    )
    return image[row_start:row_stop, column_start:column_stop]


def _row_rotation(molecules):
    """Turn an upright pair together so its longest span fits a wide panel."""
    points = [mol.GetConformer().GetPositions()[:, :2] for mol in molecules]
    xy = max(points, key=lambda p: np.linalg.norm(np.ptp(p, axis=0)))
    width, height = np.ptp(xy, axis=0)
    if width >= height:
        return 0.0
    dx, dy = xy[xy[:, 1].argmax()] - xy[xy[:, 1].argmin()]
    return float(np.degrees(np.arctan2(dy, dx)))


def plot_molecule_grid(molecules, captions, *, columns, highlights=None):
    """Draw each molecule at its own scale, without using the labels to size the drawings."""
    # NOTE: Each row is complete. Highlight indices refer to the existing atom order.
    rows = len(molecules) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False, figsize=(10.6, 2.24 * rows))
    figure.subplots_adjust(left=0.01, right=0.99, top=1 - 0.03 / rows,
                           bottom=0.16 / rows, wspace=0.06, hspace=0.235)
    for i, (axis, molecule, caption) in enumerate(zip(axes.flat, molecules, captions)):
        drawer = rdMolDraw2D.MolDraw2DCairo(900, 550)
        options = drawer.drawOptions()
        options.bondLineWidth = 3.5
        # Each matched pair has aligned coordinates. Apply the same display rotation to both ends.
        if highlights is not None:
            first = (i // columns) * columns
            options.rotate = _row_rotation(molecules[first:first + columns])
        changed = [] if highlights is None else highlights[i]
        drawer.DrawMolecule(molecule, highlightAtoms=changed)
        drawer.FinishDrawing()
        # Crop the unlabelled structure first so a long linker cannot shrink other molecules.
        image = decode_and_trim_png(drawer.GetDrawingText(), white_threshold=0.996, pad_px=4)
        box = axis.get_position()
        axis.imshow(image)
        axis.set_axis_off()
        figure.text((box.x0 + box.x1) / 2, box.y0 - 0.046 / rows, caption,
                    ha="center", va="top", fontsize=10)
    return figure
