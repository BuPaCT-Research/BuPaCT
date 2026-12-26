"""Participation ledger. The charge is an accounting rule, not a differential privacy guarantee."""
import math
import numpy as np
from ._check import integer, number

CHARGE_COEFFICIENT = 0.16 * 0.16 * 3 / 2.0


def charge(sigma, coefficient=CHARGE_COEFFICIENT):
    """Budget paid for one accepted upload with noise multiplier sigma."""
    sigma, coefficient = number("sigma", sigma), number("coefficient", coefficient)
    return coefficient / (sigma * sigma)


def budget_from_level(level, delta=1e-5):
    """Budget R_max for a level epsilon."""
    level, delta = number("level", level), number("delta", delta)
    if delta >= 1:
        raise ValueError("delta must be below one")
    log_term = math.log(1.0 / delta)
    return (math.sqrt(log_term + level) - math.sqrt(log_term)) ** 2


class BudgetGate:
    """Enforced ledger of the charged vehicles.

    A request that the remaining budget cannot cover is refused without charge and makes the vehicle
    ineligible for good. A vehicle whose remaining budget is at most 1e-6 is ineligible as well.
    """

    def __init__(self, n_vehicles, budget):
        n_vehicles = integer("n_vehicles", n_vehicles, 1)
        self.budget = number("budget", budget)
        self.paid = np.zeros(n_vehicles)
        self.eligible = np.ones(n_vehicles, dtype=bool)

    def request(self, vehicle, sigma):
        vehicle = integer("vehicle", vehicle, 0, len(self.paid))
        cost = charge(sigma)
        if not self.eligible[vehicle] or self.paid[vehicle] + cost > self.budget + 1e-12:
            self.eligible[vehicle] = False
            return False
        self.paid[vehicle] += cost
        if self.paid[vehicle] >= self.budget - 1e-6:
            self.eligible[vehicle] = False
        return True
