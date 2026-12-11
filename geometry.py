import numpy as np
from numba import njit


def pbc_diff(pos_a: np.ndarray, pos_b: np.ndarray, box_size: float = 1.0) -> np.ndarray:
    """Compute the minimum image displacement vector under periodic boundary conditions (PBC)."""
    diff = pos_a - pos_b
    return diff - box_size * np.round(diff / box_size)


def wrap_positions(positions: np.ndarray, box_size: float) -> np.ndarray:
    """Wrap coordinates into the interval [0, box_size)."""
    wrapped = np.mod(positions, box_size)
    wrapped[wrapped >= box_size] = 0.0
    return wrapped


@njit(cache=True)
def pbc_delta_1d(d: float, box_size: float) -> float:
    return d - box_size * np.round(d / box_size)


@njit(cache=True)
def wrap_1d(x: float, box_size: float) -> float:
    res = x % box_size
    if res >= box_size or res < 0.0:
        res = 0.0
    return res
