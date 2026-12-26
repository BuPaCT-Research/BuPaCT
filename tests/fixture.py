"""Deterministic synthetic rounds. Random vectors stand in for updates, so nothing is trained."""
import math
import numpy as np
from bupact import BudgetGate, Controller, Params, RoundState, Update, budget_from_level

DIM = 64


def states(rng, train, eligible, n, k=4):
    distance = rng.uniform(20, 420, (k, n))
    cover = distance <= 255.0
    gain = 10 ** rng.uniform(-12.5, -9.5, (k, n))
    contact = np.where(cover, rng.uniform(0.3, 2.0, (k, n)), 0.0)
    efficiency = np.log2(1.0 + 0.2 * gain / (4e-21 * 10 ** 0.7 * 0.5e6))
    return RoundState(cover, contact, efficiency, gain, train, np.argmin(distance, axis=0), eligible.copy())


def run(seed, n=24, rounds=20, level=4.0, **switches):
    rng = np.random.default_rng(seed)
    train, common = rng.uniform(0.22, 0.52, n), rng.normal(size=DIM)
    common /= np.linalg.norm(common)
    charged = np.arange(n) % 8 < 5                       # the gate charges only these vehicles
    gate = BudgetGate(n, budget_from_level(level))
    c = Controller(n, 4, rounds, Params(budget_level=level, **switches))
    for _ in range(rounds):
        s = states(rng, train, gate.eligible, n)
        plan = c.plan(s)
        received = []
        for v in np.where(plan.unit >= 0)[0]:
            noise, size = rng.normal(size=DIM), rng.uniform(0.1, 0.5)
            if charged[v] and not gate.request(v, plan.sigma[v]):
                continue
            sign = 1.0 if charged[v] else -1.0
            x = sign * size * common + 0.5 * plan.sigma[v] / math.sqrt(DIM) * noise
            received.append(Update(int(v), int(s.zone[v]), x, float(plan.sigma[v]), float(plan.keep[v])))
        yield s, plan, received, c.aggregate(received), c, gate
