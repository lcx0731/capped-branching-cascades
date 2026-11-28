"""Generate exact metrics and a static cascade observation figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from branching_cascades.experiment import report, encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = report()
    (args.output / 'metrics.json').write_text(json.dumps(data, default=encode, indent=2) + '\n', encoding='utf-8')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titleweight': 'bold'})
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 9.2), layout='constrained')
    fig.suptitle('Unfinished cascades are not the same as infinite cascades', fontsize=18, fontweight='bold')
    colors = ['#007f86', '#7561a6', '#cf6b36']
    scenarios = data['scenarios']
    ax = axs[0, 0]
    for s, color in zip(scenarios, colors):
        ax.loglog(range(1, len(s['pmf'])), [float(p) for p in s['pmf'][1:]], color=color, label=s['name'], lw=2)
    ax.set(title='A  Finite-size probabilities, without renormalization', xlabel='Total size T (includes the ancestor)', ylabel='P(T = n)')
    ax.legend(frameon=False, fontsize=9)
    ax = axs[0, 1]
    rows = [(s, b) for s in scenarios for b in s['budgets'] if b['cap'] in (8, 32, 128)]
    x = np.arange(len(rows))
    finite = [float(b['finite_beyond_cap']) for s, b in rows]
    infinite = [float(b['infinite']) for s, b in rows]
    ax.bar(x, infinite, color='#cf6b36', label='Infinite cascade')
    ax.bar(x, finite, bottom=infinite, color='#92c9cc', label='Finite, but exceeds budget')
    ax.set_xticks(x, [f"{s['name'][:3]}\n{b['cap']}" for s, b in rows], fontsize=9)
    ax.set(title='B  Exact decomposition of unresolved runs', xlabel='Regime and processing budget', ylabel='Probability', ylim=(0, .7))
    ax.legend(frameon=False, fontsize=9)
    ax = axs[1, 0]
    for index, style in ((0, '-'), (2, '--')):
        s = scenarios[index]
        completed = sum(s['pmf'])
        ax.plot(range(1, 31), [float(p / completed) for p in s['pmf'][1:31]],
                style, color=colors[index], lw=2.5, label=s['name'])
    ax.text(.35, .55, 'Exactly the same distribution\nafter keeping only T ≤ 128.\n\nInfinite-cascade probabilities:\n0% versus 40%.', transform=ax.transAxes, fontsize=10)
    ax.set(title='C  Completed-only logs can hide the regime', xlabel='Completed total size', ylabel='P(T = n | T ≤ 128)')
    ax.legend(frameon=False, fontsize=9)
    ax = axs[1, 1]
    for s, color, style in zip(scenarios, colors, ['-', '-', '--']):
        budgets = s['budgets'][1:]
        ax.semilogx([r['cap'] for r in budgets], [float(r['mean_among_completed']) for r in budgets],
                    style, color=color, lw=2, label=s['name'])
    ax.axhline(5, color='#555555', ls=':', lw=1.5, label='Finite-cascade mean = 5 (sub/super)')
    ax.set(title='D  A completed-only mean depends on the budget', xlabel='Individuals processed per run (budget)', ylabel='E[T | T ≤ budget]')
    ax.legend(frameon=False, fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=.15)
    fig.supxlabel('Exact rational model probabilities · synthetic independent 0/1/2-offspring laws · budget is not a generation limit', fontsize=10)
    fig.savefig(args.output / 'cascade_observation.png', dpi=180, facecolor='white', metadata={'Software': 'capped-branching-cascades'})
    plt.close(fig)
    for s in scenarios:
        b = s['budgets'][-1]
        print(s['name'], {k: float(b[k]) for k in ('completed', 'finite_beyond_cap', 'infinite', 'mean_among_completed')})
        print('simulation unresolved', s['simulation']['unresolved'], '/', s['simulation']['paths'],
              'TV', float(s['simulation']['total_variation_size_or_unresolved']))


if __name__ == '__main__':
    main()
