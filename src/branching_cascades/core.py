"""Exact total-size laws for independent 0/1/2-offspring branching."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from random import Random


def rational(value):
    if isinstance(value, F):
        return value
    if type(value) is int or isinstance(value, str):
        return F(value)
    raise TypeError("use int, Fraction, or a rational/decimal string")


def bounded_int(value, maximum, name):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    return value


@dataclass(frozen=True)
class BinaryBranching:
    """One ancestor; every individual independently has 0, 1, or 2 children."""
    p0: F
    p1: F
    p2: F

    def __post_init__(self):
        for name in ("p0", "p1", "p2"):
            object.__setattr__(self, name, rational(getattr(self, name)))
        if self.p0 <= 0 or self.p1 < 0 or self.p2 < 0 or self.p0 + self.p1 + self.p2 != 1:
            raise ValueError("require p0 > 0, p1,p2 >= 0, and p0+p1+p2 = 1")

    @property
    def offspring_mean(self):
        return self.p1 + 2 * self.p2

    @property
    def extinction_probability(self):
        return F(1) if self.p2 <= self.p0 else self.p0 / self.p2

    def conditioned_on_extinction(self):
        q = self.extinction_probability
        return BinaryBranching(self.p0 / q, self.p1, self.p2 * q)

    @property
    def expected_total_size(self):
        """None denotes +infinity, not a missing estimate."""
        mean = self.offspring_mean
        return 1 / (1 - mean) if mean < 1 else None

    @property
    def expected_size_given_extinction(self):
        return self.conditioned_on_extinction().expected_total_size

    def total_size_pmf(self, limit):
        """Tuple h with h[n]=P(T=n), including h[0]=0; never renormalized.

        H(z)=z*(p0+p1*H(z)+p2*H(z)**2). Truncation leaves every
        computed coefficient exact; omitted mass is reported separately.
        """
        bounded_int(limit, 256, "limit")
        h = [F()] * (limit + 1)
        if limit:
            h[1] = self.p0
        for n in range(2, limit + 1):
            pairs = sum((h[i] * h[n - 1 - i] for i in range(1, n - 1)), F())
            h[n] = self.p1 * h[n - 1] + self.p2 * pairs
        return tuple(h)

    def cap_summary(self, cap):
        pmf = self.total_size_pmf(cap)
        completed = sum(pmf)
        q = self.extinction_probability
        return {
            "cap": cap,
            "completed": completed,
            "finite_beyond_cap": q - completed,
            "infinite": 1 - q,
            "unresolved": 1 - completed,
            "mean_among_completed": (
                sum(n * mass for n, mass in enumerate(pmf)) / completed
                if completed else None),
        }

    def eventual_extinction_given_pending(self, pending):
        bounded_int(pending, 10001, "pending")
        return self.extinction_probability ** pending

    def tickets(self):
        """Integer ticket counts for exact rational offspring probabilities."""
        denominator = lcm(self.p0.denominator, self.p1.denominator, self.p2.denominator)
        return tuple(int(p * denominator) for p in (self.p0, self.p1, self.p2))


@dataclass(frozen=True)
class CappedRun:
    processed: int
    pending: int

    @property
    def completed(self):
        return self.pending == 0

    @property
    def total_size(self):
        return self.processed if self.completed else None


def _explore(tickets, cap, rng):
    pending, processed = 1, 0
    total, cut0, cut1 = sum(tickets), tickets[0], tickets[0] + tickets[1]
    while processed < cap and pending:
        draw = rng.randrange(total)
        children = 0 if draw < cut0 else 1 if draw < cut1 else 2
        pending += children - 1
        processed += 1
    return CappedRun(processed, pending)


def explore(model, cap, rng):
    """Stop at extinction or after cap individuals, including the ancestor."""
    bounded_int(cap, 10000, "cap")
    return _explore(model.tickets(), cap, rng)


def simulate(model, cap=128, paths=12000, seed=1729):
    bounded_int(cap, 10000, "cap")
    if type(paths) is not int or not 1 <= paths <= 100000:
        raise ValueError("paths must be an integer in [1, 100000]")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    rng, tickets = Random(seed), model.tickets()
    completed_sizes, pending_counts = {}, {}
    for _ in range(paths):
        result = _explore(tickets, cap, rng)
        pending_counts[result.pending] = pending_counts.get(result.pending, 0) + 1
        if result.completed:
            completed_sizes[result.processed] = completed_sizes.get(result.processed, 0) + 1
    completed = sum(completed_sizes.values())
    return {"paths": paths, "cap": cap, "seed": seed,
            "completed": completed, "unresolved": paths - completed,
            "completed_size_counts": completed_sizes, "pending_counts": pending_counts}
