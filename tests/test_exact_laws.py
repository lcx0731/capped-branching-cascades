from fractions import Fraction as F
from itertools import product
from math import comb

import pytest

from branching_cascades import BinaryBranching


def dwass_mass(model, n):
    """Independent multinomial coefficient formula; no tree convolution."""
    answer = F()
    for twos in range((n - 1) // 2 + 1):
        zeros, ones = twos + 1, n - 1 - 2 * twos
        multiplicity = F(comb(n, zeros) * comb(n - zeros, ones), n)
        answer += multiplicity * model.p0 ** zeros * model.p1 ** ones * model.p2 ** twos
    return answer


@pytest.mark.parametrize("probabilities", [("1/2", "1/5", "3/10"),
    ("2/5", "1/5", "2/5"), ("3/10", "1/5", "1/2"),
    ("1/4", "3/4", 0), ("1/2", 0, "1/2"), (1, 0, 0)])
def test_pgf_coefficients_against_otter_dwass_formula(probabilities):
    model = BinaryBranching(*probabilities)
    pmf = model.total_size_pmf(36)
    for n in range(1, 37):
        assert pmf[n] == dwass_mass(model, n)
    assert all(p >= 0 for p in pmf)
    assert sum(pmf) <= model.extinction_probability


def test_exhaustive_first_passage_paths():
    model = BinaryBranching("1/3", "1/6", "1/2")
    probabilities = (model.p0, model.p1, model.p2)
    pmf = model.total_size_pmf(7)
    for n in range(1, 8):
        total = F()
        for children in product(range(3), repeat=n):
            active, mass = 1, F(1)
            for count in children[:-1]:
                active += count - 1
                mass *= probabilities[count]
                if active == 0:
                    break
            else:
                if active + children[-1] - 1 == 0:
                    total += mass * probabilities[children[-1]]
        assert total == pmf[n]


def test_absorbing_queue_reference_and_conditional_extinction_identity():
    for model in (BinaryBranching("1/2", "1/5", "3/10"),
                  BinaryBranching("3/10", "1/5", "1/2")):
        state = {1: F(1)}
        pmf = model.total_size_pmf(32)
        for cap in range(33):
            assert state.get(0, 0) == sum(pmf[:cap + 1])
            # q**A is a martingale for the absorbed exploration queue.
            assert sum(mass * model.eventual_extinction_given_pending(active)
                       for active, mass in state.items()) == model.extinction_probability
            following = {}
            for active, mass in state.items():
                if active == 0:
                    following[0] = following.get(0, F()) + mass
                else:
                    for children, probability in enumerate((model.p0, model.p1, model.p2)):
                        successor = active - 1 + children
                        following[successor] = following.get(successor, F()) + mass * probability
            state = following


def test_extinction_conditioning_and_completed_only_nonidentifiability():
    original = BinaryBranching("3/10", "1/5", "1/2")
    conditioned = original.conditioned_on_extinction()
    assert original.extinction_probability == F(3, 5)
    assert conditioned == BinaryBranching("1/2", "1/5", "3/10")
    assert conditioned.extinction_probability == 1
    assert original.expected_total_size is None
    assert original.expected_size_given_extinction == conditioned.expected_total_size == 5
    left, right = original.total_size_pmf(64), conditioned.total_size_pmf(64)
    assert all(l == F(3, 5) * r for l, r in zip(left, right))
    assert tuple(p / sum(left) for p in left) == tuple(p / sum(right) for p in right)


def test_critical_extinction_does_not_imply_finite_expected_size():
    model = BinaryBranching("2/5", "1/5", "2/5")
    assert model.offspring_mean == 1 and model.extinction_probability == 1
    assert model.expected_total_size is None
    assert model.expected_size_given_extinction is None
    result = model.cap_summary(64)
    assert result["infinite"] == 0
    assert result["finite_beyond_cap"] == result["unresolved"] > 0


def test_geometric_and_catalan_special_cases():
    geometric = BinaryBranching("1/4", "3/4", 0)
    assert geometric.total_size_pmf(20)[1:] == tuple(F(1, 4) * F(3, 4) ** (n - 1) for n in range(1, 21))
    assert geometric.expected_total_size == 4
    binary = BinaryBranching("1/2", 0, "1/2").total_size_pmf(31)
    for n in range(1, 32):
        if n % 2 == 0:
            assert binary[n] == 0
        else:
            k = (n - 1) // 2
            assert binary[n] == F(comb(2 * k, k), (k + 1) * 2 ** n)


def test_cap_partition_and_completed_mean_increase():
    model = BinaryBranching("3/10", "1/5", "1/2")
    previous = 0
    for cap in (1, 2, 4, 8, 16, 32, 64):
        r = model.cap_summary(cap)
        assert r['completed'] + r['finite_beyond_cap'] + r['infinite'] == 1
        assert r['unresolved'] == r['finite_beyond_cap'] + r['infinite']
        assert previous <= r['mean_among_completed'] < 5
        previous = r['mean_among_completed']
    assert model.cap_summary(0) == {"cap": 0, "completed": 0, "finite_beyond_cap": F(3, 5),
                                    "infinite": F(2, 5), "unresolved": 1, "mean_among_completed": None}


@pytest.mark.parametrize("p0,p1,p2,error", [(0, 1, 0, ValueError),
    ("-1/10", "3/5", "1/2", ValueError), ("1/2", "-1/10", "3/5", ValueError),
    ("1/2", "3/5", "-1/10", ValueError), (1, 1, 1, ValueError),
    (0.5, "1/4", "1/4", TypeError), (True, 0, 0, TypeError), ("NaN", 0, 0, ValueError)])
def test_invalid_probabilities(p0, p1, p2, error):
    with pytest.raises(error):
        BinaryBranching(p0, p1, p2)
