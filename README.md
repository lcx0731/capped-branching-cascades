# Capped branching cascades

[![Validation](https://github.com/lcx0731/capped-branching-cascades/actions/workflows/ci.yml/badge.svg)](https://github.com/lcx0731/capped-branching-cascades/actions/workflows/ci.yml)

A small computational-probability project about what a finite simulation budget
can reveal. It computes exact total-size probabilities for binary Galton–Watson
cascades, separates unfinished finite cascades from infinite ones, and exposes
an identification failure when only completed runs are retained.

The model starts with one ancestor. Each individual independently creates zero,
one, or two children with fixed probabilities. All examples use explicitly
specified synthetic probabilities; there are no external datasets or claims
about a real contagion, financial portfolio, or network.

![Total-size probabilities, unresolved-mass decomposition, completed-only ambiguity, and budget-dependent means](results/cascade_observation.png)

## Reproduce

Python 3.11 or later; CI checks 3.11 and 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
python examples/reproduce.py
branching-cascade-demo --output /tmp/cascade-cli.json
cmp results/metrics.json /tmp/cascade-cli.json
```

The core and CLI use only the standard library. Pinned plotting/test dependencies
are in `requirements.txt`; transitive dependencies and the build backend are not
fully locked. No network access is required after installation.

The example writes `results/metrics.json` and `results/cascade_observation.png`.
Exact fractions are JSON strings such as `"3/5"`; counts are integers. Expected
sizes that are mathematically infinite are written as `"infinity"`, while an
undefined mean with no completed outcomes is `null`.

```bash
python examples/reproduce.py --output /tmp/cascade-results
cmp results/metrics.json /tmp/cascade-results/metrics.json
```

The exact calculations and fixed-seed simulation report are compared byte for
byte in CI. Seeded `random.Random` streams are checked on the supported Python
versions, not guaranteed for arbitrary future RNG implementations. Plot rendering
can vary with fonts and library versions, so PNG byte identity is not promised.

## What the budget means

`T` is the total number of individuals ever born, **including the ancestor**;
it can be infinite. Exploration maintains a queue of pending individuals.
Processing one individual removes it from the queue and adds its children.
An empty queue establishes the exact finite total size. A nonempty queue after
processing `B` individuals establishes only `T > B`.

The cap is a count of **individuals processed**, not generations, elapsed time,
or maximum population. Finishing on the final allowed individual counts as
completed. At budget zero, nothing has been processed and the ancestor remains
pending. The simulator never labels an unfinished run as infinite.

## Exact results for three synthetic models

| Regime | `(p0, p1, p2)` | Mean offspring | Extinction probability | `E[T]` | `E[T | extinction]` |
|---|---|---:|---:|---:|---:|
| Subcritical | `(0.5, 0.2, 0.3)` | 0.8 | 1 | 5 | 5 |
| Critical | `(0.4, 0.2, 0.4)` | 1.0 | 1 | infinity | infinity |
| Supercritical | `(0.3, 0.2, 0.5)` | 1.2 | 0.6 | infinity | 5 |

At budget 128, the exact probability partition is:

| Regime | Completed: `T ≤ 128` | Finite, but `T > 128` | Infinite | Mean among completed |
|---|---:|---:|---:|---:|
| Subcritical | 0.9995929711 | 0.0004070289 | 0 | 4.937733 |
| Critical | 0.9214772011 | 0.0785227989 | 0 | 9.689275 |
| Supercritical | 0.5997557826 | 0.0002442174 | 0.4 | 4.937733 |

These columns are model probabilities, not estimates from simulated trajectories.
In particular, the critical model terminates with probability one but has infinite
expected total size. Its 7.85% unfinished fraction at this budget does not represent
a positive probability of an infinite cascade. Conversely, increasing the budget
cannot eliminate the supercritical model's 40% infinite-cascade mass.

The completed-only size distributions of the displayed subcritical and
supercritical models are **exactly identical**, at every finite common budget.
Their completion probabilities differ by a factor of 0.6. Thus the ambiguity
concerns completed sizes alone: preserving the attempted-run count and unresolved
outcomes supplies information that completed-only logs discard. This is not a
claim that the two models are indistinguishable with complete observation records.

The example also simulates 12,000 paths per regime with seeds 1729, 1730, and
1731. At budget 128 it observes 9, 930, and 4,715 unresolved paths. The total
variation distances between the empirical and exact distributions over finite
sizes plus one unresolved category are approximately 0.01622, 0.02827, and
0.01791. These are descriptive Monte Carlo discrepancies, not guarantees about
unknown models. Figures and the probability table use the exact calculations.

## Method

Write the offspring probability-generating function as
`f(s)=p0+p1*s+p2*s²`, with `p0>0`, nonnegative `p1,p2`, and probabilities summing
to one. The assumption `p0>0` excludes deterministic immortal lineages and makes
conditioning on extinction meaningful in every supported model.

For the defective finite-total-size generating function `H(z)`, decomposition
at the ancestor gives `H(z)=z*f(H(z))`. Its coefficients are computed directly:

```text
h[0] = 0
h[1] = p0
h[n] = p1*h[n−1] + p2*sum(h[i]*h[n−1−i], i=1,...,n−2).
```

The computation uses `Fraction` throughout. Truncating at `B` leaves every
coefficient through `B` exact. It never rescales those coefficients to sum to one.
An independent test oracle uses the Otter–Dwass identity
`P(T=n) = P(K1+...+Kn=n−1)/n`, evaluating the coefficient by a multinomial sum.
The identity, generating-function relation, and queue interpretation are covered
in [Jim Pitman's 1997 report, Enumerations of Trees and Forests Related to Branching Processes and Random Walks](https://statistics.berkeley.edu/sites/default/files/tech-reports/482.pdf).
This repository implements the binary case from scratch and does not claim a new
branching-process result.

### Extinction and the omitted mass

The extinction probability is the smallest root of `f(q)=q` in `[0,1]`. Here
the factorization `(q−1)*(p2*q−p0)=0` gives an exact rational value:

```text
q = 1                  if p2 ≤ p0
q = p0/p2              if p2 > p0.
```

For `C_B = sum(h[1:B+1])`, the three disjoint outcomes have probabilities
`C_B`, `q−C_B`, and `1−q`. Hence unresolved mass is
`1−C_B = (q−C_B) + (1−q)`. None of these remainders is a numerical tolerance.
The unconditional expectation is `1/(1−mean_offspring)` below criticality and
infinite otherwise, as follows by summing the expected generation sizes.

### Why completed-only logs can match exactly

Given extinction, the probability of `k` children is
`p_star[k] = p[k]*q**(k−1)`: all `k` descendant families must become extinct,
and division by the ancestor's extinction probability normalizes the law.
In the supercritical binary case, this simply swaps `p0` and `p2` and leaves
`p1` unchanged. The transformed process is subcritical.

For each finite `n`, its total-size law satisfies `h_original[n]=q*h_star[n]`.
Dividing either law by its completion probability at a common budget cancels
the factor `q`. The test suite checks the equality coefficient by coefficient
and after normalization. It also checks the conditional expected total size;
for the example pair this is 5 despite the original model having infinite
unconditional expectation.

### What a pending queue reveals under a known model

With `a` pending individuals and the complete exploration history observed,
their future descendant families are independent. The conditional probability
of eventual extinction is `q**a`, including `q**0=1` for a completed run.
The simulator records pending counts, and the report averages these conditional
probabilities. Their expectation is `q`: `q**A` is a martingale for the absorbed
exploration queue, because `E[q**(A−1+K) | A]=q**(A−1)*f(q)=q**A` when `A>0`.

This is a model-based conditional probability, not proof that a particular
unfinished trajectory is infinite and not a way to estimate unknown offspring
probabilities without data. The queue test verifies the expectation identity
exactly at every budget through 32.

## API example

```python
from fractions import Fraction as F
from random import Random
from branching_cascades import BinaryBranching, explore

model = BinaryBranching("3/10", "1/5", "1/2")
assert model.extinction_probability == F(3, 5)
assert model.expected_total_size is None  # API sentinel for positive infinity
assert model.expected_size_given_extinction == 5
summary = model.cap_summary(32)
assert summary["completed"] + summary["finite_beyond_cap"] + summary["infinite"] == 1
assert model.eventual_extinction_given_pending(2) == F(9, 25)

run = explore(model, cap=128, rng=Random(17))
assert (run.total_size is not None) == run.completed
# If unfinished, run.processed is a lower bound, not the exact total size.
```

Probability inputs are integers, `Fraction` objects, or rational/decimal strings.
Binary floats and booleans are rejected. Probabilities are not silently normalized.
`total_size_pmf` includes the zero coefficient at index zero. Its limit, and the
exact `cap_summary` limit, is 0–256. Simulation allows caps of 0–10,000 and
1–100,000 paths. Pending-count conditioning supports 0–10,001, covering the
largest possible pending queue under those cap limits. Integer tickets sampled
with `randrange` implement the specified rational probabilities without rounding
them to a fixed floating-point grid.

## Validation and limits

The 25 tests include independent multinomial/Dwass coefficients in six regimes,
exhaustive first-passage paths, and an absorbing-queue probability recursion.
Special cases check geometric and Catalan distributions. Other tests cover the
extinction-conditioned model, exact remainder decomposition, the distinction
between extinction probability and expected size, cap-boundary completion,
zero-budget behavior, invalid inputs, and simulation accounting. A broad seeded
Monte Carlo check supplements the exact references. The installed CLI is run
outside the repository, and CI reproduces both reports and figures.

The coefficient algorithm uses `O(B²)` rational operations and `O(B)` stored
coefficients; rational numerator/denominator bit costs can grow. Simulation
takes at most `paths*cap` offspring draws. Limits are intended for small,
auditable examples rather than large-scale cascade forecasting.

This is an infinite-population, one-type, independent, stationary offspring
model. It does not include finite-network depletion, shared environmental shocks,
cycles, interventions, elapsed-time dynamics, or parameter estimation. A fixed
processing budget changes what is observed, not the underlying process. These
synthetic laws do not establish the probability of a real-world cascade.

Released under the [MIT License](LICENSE).
