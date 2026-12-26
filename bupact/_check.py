"""Input checks. Every public call validates its arguments before it changes any state."""
import math
import numbers
import numpy as np


def integer(name, value, low, high=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    if value < low or (high is not None and value >= high):
        raise ValueError(f"{name} is out of range")
    return int(value)


def number(name, value, low=0.0, strict=True):
    value = float(value)
    if not math.isfinite(value) or value < low or (strict and value == low):
        raise ValueError(f"{name} must be finite and {'above' if strict else 'at least'} {low}")
    return value


def array(name, value, shape, low=None, strict=False):
    a = np.asarray(value, dtype=float)
    if a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(a)) or (low is not None and np.any(a <= low if strict else a < low)):
        raise ValueError(f"{name} holds invalid values")
    return a


def mask(name, value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != bool:
        raise ValueError(f"{name} must be a boolean array of shape {shape}")
    return a


def indices(name, value, shape, high):
    a = np.asarray(value)
    if a.shape != shape or not np.issubdtype(a.dtype, np.integer) or np.any((a < 0) | (a >= high)):
        raise ValueError(f"{name} must hold integers from 0 to {high - 1} with shape {shape}")
    return a
