"""Reproducible synthetic extinction, truncation, and censoring study."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

from .core import BinaryBranching, simulate


def scenario(name, model, seed):
    limit, cap = 128, 128
    pmf = model.total_size_pmf(limit)
    simulation = simulate(model, cap=cap, paths=12000, seed=seed)
    paths = simulation['paths']
    empirical = {n: F(count, paths) for n, count in simulation['completed_size_counts'].items()}
    unresolved = F(simulation['unresolved'], paths)
    distance = (sum(abs(empirical.get(n, 0) - pmf[n]) for n in range(1, cap + 1))
                + abs(unresolved - (1 - sum(pmf)))) / 2
    model_extinction_average = sum(count * model.eventual_extinction_given_pending(pending)
                                  for pending, count in simulation['pending_counts'].items()) / paths
    completed = simulation['completed']
    simulation['mean_among_completed'] = (
        F(sum(n * count for n, count in simulation['completed_size_counts'].items()), completed)
        if completed else None)
    simulation['total_variation_size_or_unresolved'] = distance
    simulation['mean_model_extinction_probability_given_pending'] = model_extinction_average
    simulation['completed_size_counts'] = [
        {"size": n, "count": count} for n, count in sorted(simulation['completed_size_counts'].items())]
    simulation['pending_counts'] = [
        {"pending": n, "count": count} for n, count in sorted(simulation['pending_counts'].items())]
    return {"name": name, "offspring_probabilities": (model.p0, model.p1, model.p2),
            "offspring_mean": model.offspring_mean,
            "extinction_probability": model.extinction_probability,
            "expected_total_size": model.expected_total_size if model.expected_total_size is not None else "infinity",
            "expected_size_given_extinction": model.expected_size_given_extinction
                if model.expected_size_given_extinction is not None else "infinity",
            "pmf": pmf,
            "budgets": [model.cap_summary(n) for n in (0, 1, 2, 4, 8, 16, 32, 64, 128)],
            "simulation": simulation}


def report():
    models = [BinaryBranching("1/2", "1/5", "3/10"), BinaryBranching("2/5", "1/5", "2/5"),
              BinaryBranching("3/10", "1/5", "1/2")]
    names = ["Subcritical", "Critical", "Supercritical"]
    scenarios = [scenario(name, model, 1729 + i) for i, (name, model) in enumerate(zip(names, models))]
    first, last = scenarios[0]['pmf'], scenarios[2]['pmf']
    assert tuple(p / sum(first) for p in first) == tuple(p / sum(last) for p in last)
    return {"data": "Explicit synthetic binary offspring laws; one initial ancestor; independent offspring.",
            "completed_only_laws_equal": True, "scenarios": scenarios}


def encode(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(report(), default=encode, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
