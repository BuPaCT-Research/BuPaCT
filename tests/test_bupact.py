import copy
import dataclasses
import json
import math
import unittest
from pathlib import Path
import numpy as np
from bupact import (BudgetGate, Controller, budget_from_level, capacity_ratio, charge, exhausted_bounds, loss_probability,
                    paid_upload_limit)
from bupact.controller import reference_energy, share_bandwidth
from tests.fixture import run


class Ledger(unittest.TestCase):
    def test_reported_limits(self):
        b = budget_from_level(4.0)
        self.assertAlmostEqual(b, 0.29765199160262806, places=14)
        self.assertEqual([paid_upload_limit(b, s) for s in (0.92, 1.10, 2.55, 2.95)], [6, 9, 50, 67])
        self.assertAlmostEqual(capacity_ratio(9, 24, 4, 3, 60), 0.30)

    def test_refusal_is_not_charged(self):
        g = BudgetGate(1, 2.5 * charge(1.0))
        self.assertEqual([g.request(0, 1.0) for _ in range(4)], [True, True, False, False])
        self.assertAlmostEqual(g.paid[0], 2 * charge(1.0))
        self.assertFalse(g.eligible[0])

    def test_exhaustion_bounds(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            n, limit = int(rng.integers(1, 12)), int(rng.integers(1, 9))
            paid = np.zeros(n, dtype=int)
            for _ in range(int(rng.integers(0, n * limit + 1))):
                paid[rng.choice(np.where(paid < limit)[0], p=None)] += 1
                lo, hi = exhausted_bounds(int(paid.sum()), n, limit)
                self.assertTrue(lo <= int((paid == limit).sum()) <= hi)


class Analysis(unittest.TestCase):
    def test_loss(self):
        b, t = 0.65e6 / 3, 1.63
        self.assertAlmostEqual(loss_probability(0.44 * b * math.log2(101) * t, b, t, 100.0), 0.0080, places=4)
        self.assertAlmostEqual(loss_probability(6.5e6 * 0.65 * 20 / 36, b, t, 100.0), 0.5894, places=4)
        self.assertEqual(loss_probability(1.0, b, 0.0, 100.0), 1.0)
        f = np.random.default_rng(2).gamma(2.0, 0.5, 200000)
        need = 0.44 * math.log2(11) * 1.2
        self.assertAlmostEqual(float(np.mean(np.log2(1 + 10 * f) < need)), loss_probability(need * b * t, b, t, 10.0), places=2)

    def test_bandwidth_is_feasible_and_not_improvable(self):
        rng = np.random.default_rng(3)
        for m in (1, 2, 3):
            cost, low, high = rng.uniform(0.1, 2, m), np.full(m, 1e5), np.full(m, 0.85 * 0.65e6)
            b = share_bandwidth(cost, low, high, 0.65e6)
            self.assertLessEqual(b.sum(), 0.65e6 * (1 + 1e-9))
            for _ in range(300):
                q = np.clip(b + rng.normal(0, 2e4, m), low, high)
                q *= min(1.0, 0.65e6 / q.sum())
                if np.all(q >= low):
                    self.assertGreaterEqual(np.sum(cost / q), np.sum(cost / b) * (1 - 1e-9))

    def test_reference_energy_dense(self):
        self.assertAlmostEqual(reference_energy(2.0, 1.0), 1.045)


class Control(unittest.TestCase):
    def test_golden(self):
        """Expected values come from the original experiment controller on the same inputs."""
        for case in json.loads((Path(__file__).parent / "golden.json").read_text()):
            for want, (_, plan, received, agg, c, _) in zip(case["rounds"], run(case["seed"], case["n"], len(case["rounds"]), case["level"])):
                on = np.where(plan.unit >= 0)[0]
                self.assertEqual(plan.unit.tolist(), want["unit"])
                self.assertEqual(plan.bits[on].tolist(), want["bits"])
                self.assertEqual(len(received), want["received"])
                for got, key in ((plan.sigma[on], "sigma"), (plan.bandwidth_hz[on], "bandwidth"), (plan.keep[on], "keep"), (agg[:6], "aggregate")):
                    np.testing.assert_allclose(got, want[key], rtol=1e-8, atol=1e-10)

    def test_invariants(self):
        for level in (2.0, 4.0):
            for _, plan, _, _, c, gate in run(9, level=level):
                self.assertTrue(np.all(gate.paid <= gate.budget + 1e-12))
                for k in range(4):
                    self.assertLessEqual(plan.bandwidth_hz[plan.unit == k].sum(), 0.65e6 * (1 + 1e-9))
                    self.assertLessEqual((plan.unit == k).sum(), 3)
                on = plan.unit >= 0
                self.assertTrue(np.all((plan.sigma[on] >= 1.05) & (plan.sigma[on] <= 2.95)))

    def test_empty_reception_and_empty_ledger(self):
        c = Controller(4, 1, 5)
        self.assertIsNone(c.aggregate([]))
        self.assertEqual(c._sigma(0.0, 30.0), 2.95)


class Boundaries(unittest.TestCase):
    """Invalid input is rejected before any state changes."""

    def test_loss_is_stable(self):
        self.assertEqual(loss_probability(2350000.0, 216666.0, 0.005, 100.0), 1.0)
        self.assertEqual(loss_probability(0.0, 1.0, 1.0, 10.0), 0.0)
        self.assertEqual(loss_probability(0.0, 1.0, 0.0, 10.0), 1.0)
        self.assertEqual(loss_probability(5.0, 1.0, -0.1, 10.0), 1.0)
        tiny = 2.0 * math.expm1(1e-9 * math.log(2.0))
        self.assertAlmostEqual(loss_probability(1e-9, 1.0, 1.0, 1.0) / (0.5 * tiny * tiny), 1.0, places=6)
        near = [loss_probability(math.log2(1.0 + y / 2.0), 1.0, 1.0, 1.0) for y in (1.0 - 1e-9, 1.0 + 1e-9)]
        self.assertAlmostEqual(near[0], near[1], places=8)
        for bad in ((-1.0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 0), (math.nan, 1, 1, 1), (1, 1, math.nan, 1), (1, 1, math.inf, 1), (1, math.inf, 1, 1)):
            with self.assertRaises(ValueError):
                loss_probability(*bad)

    def test_ledger_and_bounds(self):
        self.assertEqual(exhausted_bounds(20, 2, 10), (2, 2))
        for bad in ((21, 2, 10), (-1, 2, 10), (1, 0, 10), (1, 2, 0)):
            with self.assertRaises(ValueError):
                exhausted_bounds(*bad)
        for bad in (-1.0, 0.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                charge(bad)
        g = BudgetGate(3, 1.0)
        for v, s, error in ((-1, 1.0, ValueError), (3, 1.0, ValueError), (1.0, 1.0, TypeError), (True, 1.0, TypeError), (1, math.nan, ValueError), (1, -1.0, ValueError)):
            with self.assertRaises(error):
                g.request(v, s)
        self.assertTrue(np.all(g.paid == 0) and np.all(g.eligible))

    def test_bandwidth_limits(self):
        with self.assertRaises(ValueError):
            share_bandwidth(np.ones(3), np.full(3, 1e5), np.full(3, 2e5), 2e5)
        np.testing.assert_array_equal(share_bandwidth(np.ones(2), np.full(2, 1e5), np.full(2, 2e5), 2e5), np.full(2, 1e5))
        np.testing.assert_array_equal(share_bandwidth(np.ones(1), np.array([1e5]), np.array([0.85 * 0.65e6]), 0.65e6), [0.85 * 0.65e6])
        for bad in ((np.ones(2), np.ones(3), np.ones(2), 9.0), (np.array([1.0, math.nan]), np.ones(2), np.ones(2), 9.0), (np.ones(2), 2 * np.ones(2), np.ones(2), 9.0)):
            with self.assertRaises(ValueError):
                share_bandwidth(*bad)

    def test_controller_state_is_untouched(self):
        *_, (state, _, received, _, c, _) = run(5, rounds=6)
        c.horizon = 99
        before = copy.deepcopy(c.__dict__)
        nan_gain, bad_zone = state.gain.copy(), state.zone.copy()
        nan_gain[0, 0], bad_zone[0] = math.nan, 4
        for change in (dict(gain=nan_gain), dict(zone=bad_zone), dict(train_s=state.train_s[:-1]), dict(eligible=state.eligible.astype(int)), dict(contact_s=-state.contact_s - 1)):
            with self.assertRaises(ValueError):
                c.plan(dataclasses.replace(state, **change))
        first, last = received[0], received[-1]
        for change in (dict(vehicle=-1), dict(vehicle=24), dict(vehicle=first.vehicle), dict(zone=4), dict(sigma=math.nan), dict(keep=1.5), dict(delta=last.delta[:-1]), dict(delta=last.delta * math.nan)):
            with self.assertRaises(ValueError):
                c.aggregate(received[:-1] + [dataclasses.replace(last, **change)])
        for key, value in before.items():
            np.testing.assert_equal(c.__dict__[key], value)
        with self.assertRaises(ValueError):
            Controller(24, 4, 60, dataclasses.replace(c.p, bandwidth_hz=0.2e6))


if __name__ == "__main__":
    unittest.main()
