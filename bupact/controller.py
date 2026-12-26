"""One controller object per episode. Call `plan` before a round and `aggregate` after reception."""
from dataclasses import dataclass
from statistics import NormalDist
from typing import List, Optional, Sequence
import math
import numpy as np
from ._check import array, indices, integer, mask, number
from .ledger import CHARGE_COEFFICIENT, budget_from_level, charge


@dataclass(frozen=True)
class Params:
    budget_level: float = 4.0
    round_s: float = 2.0
    bandwidth_hz: float = 0.65e6
    per_unit: int = 3
    transmit_w: float = 0.20
    noise_w_hz: float = 4.0e-21
    noise_factor: float = 10.0 ** 0.7
    full_payload_bits: float = 6.5e6
    clip_norm: float = 0.50
    use_pacing: bool = True
    fixed_sigma: float = 0.92          # used only without pacing
    use_trust: bool = True
    use_screen: bool = True


@dataclass
class RoundState:
    """Information available before a round. K units by N vehicles."""
    in_coverage: np.ndarray            # (K, N) bool
    contact_s: np.ndarray              # (K, N) predicted contact, at most the round length
    efficiency: np.ndarray             # (K, N) spectral efficiency at 0.5 MHz, bit/s/Hz
    gain: np.ndarray                   # (K, N) large-scale channel gain
    train_s: np.ndarray                # (N,) local training time
    zone: np.ndarray                   # (N,) zone index in 0..K-1
    eligible: np.ndarray               # (N,) bool, reported by the budget gate


@dataclass
class Plan:
    unit: np.ndarray                   # (N,) serving unit, -1 if not requested
    bandwidth_hz: np.ndarray
    keep: np.ndarray
    bits: np.ndarray
    sigma: np.ndarray


@dataclass
class Update:
    vehicle: int
    zone: int
    delta: np.ndarray
    sigma: float
    keep: float


def logistic(x, limit):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -limit, limit)))


def share_bandwidth(cost, low, high, total):
    """Minimize sum(cost / b) subject to sum(b) <= total and low <= b <= high."""
    total, m = number("total", total), np.size(cost)
    cost, low, high = (array(a, b, (m,), 0.0, True) for a, b in (("cost", cost), ("low", low), ("high", high)))
    if m == 0 or np.any(low > high) or float(np.sum(low)) > total * (1 + 1e-12):
        raise ValueError("the lower limits are infeasible")
    if np.sum(high) <= total:
        return high.copy()
    lo, hi = 1e-24, float(np.max(cost / np.maximum(low ** 2, 1e-12))) * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.clip(np.sqrt(cost / max(mid, 1e-30)), low, high))) > total:
            lo = mid
        else:
            hi = mid
    return np.clip(np.sqrt(cost / max(hi, 1e-30)), low, high)


def reference_energy(sigma, keep, clip_norm=0.5):
    """Energy expected by the screen for an honest compressed update."""
    keep = float(np.clip(keep, 0.05, 1.0))
    share = 1.0
    if keep < 0.999:
        z = NormalDist().inv_cdf(1.0 - keep / 2.0)
        share = keep + math.sqrt(2.0 / math.pi) * z * math.exp(-0.5 * z * z)
    return (clip_norm * sigma) ** 2 * share + 0.045 * min(1.0, 1.15 * share)


def geometric_median(points, weights, max_steps=12, tolerance=1e-5):
    """Weighted Weiszfeld iteration started at the weighted mean."""
    if len(points) == 1:
        return points[0].copy()
    w = weights / max(float(np.sum(weights)), 1e-12)
    z = np.sum(points * w[:, None], axis=0)
    for _ in range(max_steps):
        inverse = w / np.maximum(np.linalg.norm(points - z[None, :], axis=1), 1e-6)
        new = np.sum(points * inverse[:, None], axis=0) / max(float(np.sum(inverse)), 1e-12)
        moved = float(np.linalg.norm(new - z))
        z = new
        if moved < tolerance:
            break
    return z


class Controller:
    def __init__(self, n_vehicles, n_units, n_rounds, params: Params = Params()):
        self.n, self.k = integer("n_vehicles", n_vehicles, 1), integer("n_units", n_units, 1)
        self.horizon, self.p = integer("n_rounds", n_rounds, 1), params
        integer("per_unit", params.per_unit, 1)
        for name in ("round_s", "bandwidth_hz", "transmit_w", "noise_w_hz", "noise_factor", "full_payload_bits", "clip_norm", "fixed_sigma"):
            number(name, getattr(params, name))
        if 0.10e6 > 0.85 * params.bandwidth_hz or params.per_unit * 0.10e6 > params.bandwidth_hz * (1 + 1e-12):
            raise ValueError("bandwidth_hz cannot serve per_unit vehicles at 0.10 MHz each")
        self.budget = budget_from_level(params.budget_level)
        self.round = 0
        self.paid = np.zeros(n_vehicles)            # controller ledger, every requested vehicle
        self.trust = np.zeros(n_vehicles)
        self.alignment = np.full(n_vehicles, 0.12)
        self.received = np.zeros(n_vehicles)
        self.credit = np.ones(n_units)
        self._scarcity = np.ones(n_units)

    def plan(self, s: RoundState) -> Plan:
        if self.round >= self.horizon:
            raise ValueError("the episode is over")
        s = self._checked(s)
        p, n = self.p, self.n
        out = Plan(np.full(n, -1), np.zeros(n), np.zeros(n), np.zeros(n, dtype=int), np.zeros(n))
        balance = np.maximum(0.0, self.budget - self.paid)
        prior = logistic(self.trust + 1.4, 12.0) if p.use_trust else np.ones(n)
        active = max(4.0, float(np.sum(s.eligible & (prior >= 0.12))))
        rate = min(1.0, self.k * p.per_unit / active)
        remaining = max(1, self.horizon - self.round)
        uploads = max(1.0, rate * float(remaining) * 1.15 + 0.8)
        self._scarcity = float(np.mean(self.credit)) / np.maximum(self.credit, 1.0)
        used = np.zeros(n, dtype=bool)
        for k in range(self.k):
            c = np.where(s.in_coverage[k] & s.eligible & ~used)[0]
            if len(c) == 0:
                continue
            left = np.minimum(p.round_s, s.contact_s[k, c]) - s.train_s[c]
            long_enough = left >= 0.45
            if np.any(long_enough):
                c, left = c[long_enough], left[long_enough]
            else:
                left = np.maximum(left, 0.15)
            if p.use_trust:
                trusted = prior[c] >= 0.10
                if np.any(trusted):
                    c, left = c[trusted], left[trusted]
            score = ((0.06 + balance[c] / self.budget) ** 1.55 * (0.15 + prior[c]) * (0.55 + 0.45 * self._scarcity[s.zone[c]])
                     * np.maximum(s.efficiency[k, c] * left, 0.2) ** 0.60)
            pick = c[np.argsort(-score)[:p.per_unit]]
            used[pick] = True
            out.unit[pick] = k
            for v in pick:
                out.sigma[v] = self._sigma(balance[v], uploads) if p.use_pacing else p.fixed_sigma
            self._transmission(k, pick, s, out)
        for v in np.where(out.unit >= 0)[0]:
            self.paid[v] = min(self.budget, self.paid[v] + charge(out.sigma[v]))
        self.round += 1
        return out

    def _checked(self, s):
        pair, one = (self.k, self.n), (self.n,)
        return RoundState(mask("in_coverage", s.in_coverage, pair), array("contact_s", s.contact_s, pair, 0.0), array("efficiency", s.efficiency, pair, 0.0),
                          array("gain", s.gain, pair, 0.0), array("train_s", s.train_s, one, 0.0), indices("zone", s.zone, one, self.k), mask("eligible", s.eligible, one))

    @staticmethod
    def _sigma(balance, uploads):
        b = max(balance, 1e-5)
        paced = math.sqrt(CHARGE_COEFFICIENT * uploads / b)
        affordable = math.sqrt(CHARGE_COEFFICIENT / max(0.98 * b, 1e-7))
        return float(np.clip(max(paced, affordable), 1.05, 2.95))

    def _transmission(self, k, pick, s, out):
        p = self.p
        left = np.maximum(0.18, np.minimum(p.round_s, s.contact_s[k, pick]) - s.train_s[pick])
        weight = self._scarcity[s.zone[pick]] / (0.35 + out.sigma[pick] ** 2)
        cost = weight / (np.maximum(s.efficiency[k, pick], 0.5) * left)
        band = share_bandwidth(cost, np.full(len(pick), 0.10e6), np.full(len(pick), 0.85 * p.bandwidth_hz), p.bandwidth_hz)
        out.bandwidth_hz[pick] = band
        for v, b, t in zip(pick, band, left):
            snr = p.transmit_w * s.gain[k, v] / max(p.noise_w_hz * p.noise_factor * b, 1e-24)
            planned = 0.44 * b * math.log2(1.0 + snr) * t
            out.bits[v] = 8 if planned < 1.2e6 else 12
            out.keep[v] = float(np.clip(planned / (p.full_payload_bits * (out.bits[v] + 4.0) / 36.0), 0.12, 0.90))

    def aggregate(self, updates: Sequence[Update]) -> Optional[np.ndarray]:
        """Return the aggregate, or None if nothing was received."""
        if not updates:
            return None
        p, m, size = self.p, len(updates), (np.size(updates[0].delta),)
        for u in updates:
            integer("vehicle", u.vehicle, 0, self.n)
            integer("zone", u.zone, 0, self.k)
            number("sigma", u.sigma)
            if number("keep", u.keep) > 1:
                raise ValueError("keep must not exceed one")
            array("delta", u.delta, size)
        if size == (0,) or len({int(u.vehicle) for u in updates}) != m:
            raise ValueError("updates must be nonempty and come from distinct vehicles")
        x = np.stack([np.asarray(u.delta, dtype=float) for u in updates])
        v = np.array([u.vehicle for u in updates])
        zone = np.array([u.zone for u in updates])
        excess = np.zeros(m)
        if p.use_screen:
            for i, u in enumerate(updates):
                ratio = max(float(np.dot(x[i], x[i])), 1e-9) / max(reference_energy(u.sigma, u.keep, p.clip_norm), 1e-6)
                excess[i] = max(0.0, abs(math.log(ratio)) - 0.34)
        screen = np.exp(-9.0 * excess)
        prior = logistic(self.trust[v] + 1.0, 10.0) if p.use_trust else np.ones(m)
        anchor = geometric_median(x, np.maximum(screen * prior, 1e-4))
        size = max(float(np.linalg.norm(anchor)), 1e-6)
        cosine = np.array([float(np.dot(y, anchor)) / (max(float(np.linalg.norm(y)), 1e-6) * size) for y in x])
        factor = np.ones(m)
        posterior = np.ones(m)
        if p.use_trust:
            for i in range(m):
                self._update_trust(v[i], cosine[i], excess[i])
            posterior = logistic(self.trust[v] + 0.6, 12.0)
            factor = np.where(cosine < -0.05, 0.01, np.where(cosine < 0.01, 0.20, 1.0))
        keep = np.array([u.keep for u in updates])
        weight = screen * posterior * factor * np.sqrt(np.maximum(keep, 0.10))
        means: List[np.ndarray] = []
        shares: List[float] = []
        for z in np.unique(zone):
            i = np.where(zone == z)[0]
            total = float(np.sum(weight[i]))
            if total <= 1e-6:
                continue
            means.append(np.sum(x[i] * weight[i, None], axis=0) / total)
            shares.append(self._scarcity[z] ** 0.80)
            self.credit[z] += float(np.sum(screen[i] * posterior[i] * factor[i]))
        if not means:
            return anchor
        share = np.array(shares) / np.sum(shares)
        return np.sum(np.stack(means) * share[:, None], axis=0)

    def _update_trust(self, v, cosine, excess):
        self.received[v] += 1.0
        penalty = 10.0 * max(0.0, -cosine - 0.02) + 7.0 * excess
        if self.received[v] >= 3 and cosine < -0.05 and self.alignment[v] > 0.04:
            self.trust[v] = min(self.trust[v], -1.0) - (2.6 + penalty)
        else:
            gain = 0.28 if excess == 0.0 and cosine >= 0.02 else 0.0
            self.trust[v] = float(np.clip(self.trust[v] + gain - penalty, -9.0, 3.0))
        self.alignment[v] = 0.70 * self.alignment[v] + 0.30 * cosine
