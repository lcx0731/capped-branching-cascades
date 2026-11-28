from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
import subprocess
import sys

import pytest

from branching_cascades import BinaryBranching, explore, simulate


class Tickets:
    def __init__(self, values):
        self.values = iter(values)

    def randrange(self, n):
        value = next(self.values)
        assert 0 <= value < n
        return value


def test_finishing_exactly_at_cap_and_unresolved_status():
    model = BinaryBranching("1/3", "1/3", "1/3")
    complete = explore(model, 2, Tickets([1, 0]))
    assert complete.completed and complete.processed == complete.total_size == 2
    censored = explore(model, 2, Tickets([2, 1]))
    assert not censored.completed and censored.pending == 2 and censored.total_size is None
    initial = explore(model, 0, Tickets([]))
    assert initial.processed == 0 and initial.pending == 1 and initial.total_size is None
    assert model.eventual_extinction_given_pending(0) == 1


def test_ticket_law_and_independent_scalar_simulation_agree():
    model = BinaryBranching("1/2", "1/3", "1/6")
    assert model.tickets() == (3, 2, 1)
    observed = [explore(model, 1, Tickets([i])).pending for i in range(6)]
    assert observed == [0, 0, 0, 1, 1, 2]
    rng, sizes, pending = Random(531), {}, {}
    for _ in range(300):
        result = explore(model, 20, rng)
        pending[result.pending] = pending.get(result.pending, 0) + 1
        if result.completed:
            sizes[result.total_size] = sizes.get(result.total_size, 0) + 1
    result = simulate(model, cap=20, paths=300, seed=531)
    assert result['completed_size_counts'] == sizes
    assert result['pending_counts'] == pending


def test_seeded_censoring_matches_exact_probability_with_broad_tolerance():
    model = BinaryBranching("3/10", "1/5", "1/2")
    result = simulate(model, cap=16, paths=15000, seed=41)
    assert result['completed'] + result['unresolved'] == 15000
    assert sum(result['pending_counts'].values()) == 15000
    assert sum(result['completed_size_counts'].values()) == result['completed']
    assert abs(result['unresolved'] / 15000 - float(model.cap_summary(16)['unresolved'])) < .02


def test_zero_budget_degenerate_case_and_invalid_limits():
    model = BinaryBranching(1, 0, 0)
    assert model.total_size_pmf(3) == (0, 1, 0, 0)
    assert simulate(model, 0, 10)['unresolved'] == 10
    assert simulate(model, 1, 10)['completed_size_counts'] == {1: 10}
    for bad in (-1, 257, 1.5, True):
        with pytest.raises(ValueError):
            model.total_size_pmf(bad)
    for bad in (-1, 10001, True):
        with pytest.raises(ValueError):
            explore(model, bad, Random(1))
    with pytest.raises(ValueError):
        simulate(model, paths=0)
    with pytest.raises(TypeError):
        simulate(model, seed="1")


def test_installed_cli_outside_repository(tmp_path):
    command = str(Path(sys.executable).with_name('branching-cascade-demo'))
    target = tmp_path / 'metrics.json'
    subprocess.run([command, '--output', str(target)], cwd=tmp_path,
                   check=True, capture_output=True, text=True)
    data = json.loads(target.read_text())
    assert data['scenarios'][2]['extinction_probability'] == '3/5'
    assert data['scenarios'][2]['expected_total_size'] == 'infinity'
    assert data['completed_only_laws_equal'] is True
