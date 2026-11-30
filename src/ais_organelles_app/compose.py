"""Instance maps pasted onto one grid, their ids made unique. No server."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from enum import Enum

import numpy as np


class Overlap(str, Enum):
    """Who keeps a voxel that two maps claim."""

    FIRST = "FIRST"
    LAST = "LAST"
    REFUSE = "REFUSE"


def paste(
    target: np.ndarray,
    axes: Sequence[str],
    labels: np.ndarray,
    matrix: np.ndarray,
    offset: np.ndarray,
    frame_axes: Sequence[str],
    id_offset: int,
    overlap: Overlap,
) -> int:
    """Paste `labels` (non-zero ids, shifted by `id_offset`) into `target` through ``frame_axes = matrix @ index + offset``.

    `target`'s dims are `axes`; nearest voxel centre, so a crop pastes exactly. Returns how many
    voxels two maps claimed.
    """
    rows = [list(frame_axes).index(axis) for axis in axes]
    a, b = np.asarray(matrix)[rows], np.asarray(offset)[rows]
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"A {labels.ndim}-axis map cannot be pasted onto {list(axes)} one to one")
    shape = np.array(labels.shape)
    bounds = np.array(target.shape)

    corners = np.array(list(itertools.product(*[(-0.5, size - 0.5) for size in shape])))
    on = corners @ a.T + b
    low = np.clip(np.floor(on.min(axis=0) + 0.5).astype(int), 0, bounds)
    high = np.clip(np.ceil(on.max(axis=0) - 0.5).astype(int) + 1, 0, bounds)
    if np.any(high <= low):
        return 0
    grid = np.stack(
        np.meshgrid(*[np.arange(lo, hi) for lo, hi in zip(low, high, strict=True)], indexing="ij"), axis=-1
    ).reshape(-1, len(axes))
    source = np.rint(np.linalg.solve(a, (grid - b).T).T).astype(int)
    inside = np.all((source >= 0) & (source < shape), axis=1)
    grid, source = grid[inside], source[inside]
    values = labels[tuple(source.T)]
    found = values > 0
    grid, values = grid[found], values[found].astype(target.dtype) + id_offset

    current = target[tuple(grid.T)]
    clash = current > 0
    if overlap is Overlap.REFUSE and clash.any():
        raise ValueError(f"{int(clash.sum())} voxels are claimed by two maps")
    if overlap is Overlap.FIRST:
        grid, values = grid[~clash], values[~clash]
    target[tuple(grid.T)] = values
    return int(clash.sum())
