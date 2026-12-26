"""Closed forms used in the paper."""
import math
from ._check import integer, number
from .ledger import charge


def paid_upload_limit(budget, sigma):
    """Largest number of uploads that a budget can pay at a fixed multiplier."""
    return math.floor(number("budget", budget, strict=False) / charge(sigma) + 1e-9)


def capacity_ratio(limit, n_vehicles, n_units, per_unit, n_rounds):
    """Ledger capacity over an evenly spread admission load. Descriptive, not a bound."""
    limit = integer("limit", limit, 0)
    n, k, m, t = (integer(a, b, 1) for a, b in (("n_vehicles", n_vehicles), ("n_units", n_units), ("per_unit", per_unit), ("n_rounds", n_rounds)))
    return limit * n / (k * m * t)


def exhausted_bounds(paid_uploads, n_vehicles, limit):
    """Bounds on the number of vehicles that have paid `limit` times."""
    n, limit = integer("n_vehicles", n_vehicles, 1), integer("limit", limit, 1)
    paid = integer("paid_uploads", paid_uploads, 0, n * limit + 1)
    return max(0, paid - n * (limit - 1)), paid // limit


def loss_probability(payload_bits, bandwidth_hz, interval_s, planning_snr):
    """Loss under unit-mean gamma fading with shape two, given the actual transmission interval.

    An interval of zero or less means that training did not finish in time, so the upload is lost
    for every payload. With a positive interval, an empty payload is never lost.
    """
    payload, band = number("payload_bits", payload_bits, strict=False), number("bandwidth_hz", bandwidth_hz)
    snr, interval = number("planning_snr", planning_snr), number("interval_s", interval_s, -math.inf)
    if interval <= 0:
        return 1.0
    exponent = payload / band / interval * math.log(2.0)
    if exponent > 700.0:
        return 1.0
    y = 2.0 * (math.expm1(exponent) / snr)
    if y > 700.0:
        return 1.0
    if y < 1.0:  # positive series, no cancellation
        term, total = 0.5 * y * y, 0.0
        for j in range(3, 30):
            total += term
            term *= y / j
        return math.exp(-y) * total
    return 1.0 - (1.0 + y) * math.exp(-y)
