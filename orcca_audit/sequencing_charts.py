"""Live H1d figures rendered from the current research session."""

from io import BytesIO

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from .sequencing_stats import BASELINE, EXPLICIT, OPENING, LATE_WINDOW


INK, MUTED, GRID = '#17283a', '#526273', '#e4e9ed'
TEAL, OCHRE = '#116b65', '#a25624'


def _style(ax, *, grid='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=.75)
    ax.set_axisbelow(True)


def _png(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=165, facecolor='white')
    return buffer.getvalue()


def rollout(county):
    figure = Figure(figsize=(12.5, 4.0), layout='constrained')
    panels = [(OPENING, 'A  Opening position', 'Share of own peak (%)'),
              (BASELINE, 'B  Time to scale', 'Months to 90% of own peak'),
              (LATE_WINDOW, 'C  Post-approval expansion', 'Documented starts, months +4 to +6')]
    displacements = {OPENING: {'Lewis': (-5, 8), 'Putnam': (-3, -13)},
                     BASELINE: {'Lewis': (-5, -12), 'Putnam': (-4, -13)},
                     LATE_WINDOW: {'Cayuga': (6, -12), 'Erie': (-3, 7), 'Ulster': (4, 8),
                                   'Lewis': (-5, -13), 'Putnam': (5, -13)}}
    for ax, (endpoint, label, unit) in zip(figure.subplots(1, 3), panels):
        known = county.dropna(subset=['pct_early', endpoint])
        ax.scatter(known.pct_early, known[endpoint], c=np.where(known.more_early, TEAL, OCHRE),
                   ec='white', lw=.75, s=47, zorder=3)
        if len(known) <= 12:
            for x, y, name in zip(known.pct_early, known[endpoint], known.county):
                dx, dy = displacements[endpoint].get(name, ((-5 if x >= 85 else 5), 5))
                ax.annotate(name, (x, y), xytext=(dx, dy), textcoords='offset points',
                            ha='left' if dx >= 0 else 'right', fontsize=8, color=INK)
        if known.empty:
            ax.text(.5, .5, 'No usable observations', transform=ax.transAxes, ha='center', color=MUTED)
        max_x = known.pct_early.max() if len(known) else 100
        ax.set(xlim=(-5, min(105, max(80, max_x + 11))), xlabel='Early-start strategies (%)', ylabel=unit)
        ax.margins(y=.16)
        ax.axvline(50, ls='--', color=MUTED, alpha=.45, lw=.9, zorder=2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_title(label, loc='left', color=INK, fontweight='bold', fontsize=11)
        _style(ax)
    figure.supxlabel('Orange: below 50% early  •  Teal: at least 50% early', color=MUTED, fontsize=9)
    return _png(figure)


def sensitivity(omissions, trajectory, county_name):
    names = omissions.omitted_county.unique().tolist()
    figure = Figure(figsize=(11.8, max(4.5, 1.8 + .30 * len(names))), layout='constrained')
    ax, bx = figure.subplots(1, 2, gridspec_kw={'width_ratios': [1.08, 1]})
    ys = np.arange(len(names))
    series = [(BASELINE, 'Time to peak, baseline', OCHRE, 'o'),
              (EXPLICIT, 'Time to peak, explicit status', MUTED, 's'),
              (LATE_WINDOW, 'Starts in months +4 to +6', TEAL, '^')]
    for offset, (endpoint, label, color, marker) in zip((-.19, 0, .19), series):
        values = omissions.loc[omissions.endpoint.eq(endpoint)].set_index('omitted_county').reindex(names)
        ax.scatter(values.rho.astype(float), ys + offset, color=color, marker=marker, label=label, s=27, zorder=3)
    if omissions.rho.isna().all():
        ax.text(.5, .5, 'Rank estimates unavailable', transform=ax.transAxes, color=MUTED, ha='center')
    ax.set(xlim=(-1.06, 1.06), yticks=ys, yticklabels=names, xlabel='Spearman rank correlation (ρ)')
    ax.invert_yaxis()
    ax.axvline(0, color=GRID)
    ax.set_title('A  Full sample and each county omitted', loc='left', fontweight='bold', color=INK, fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), frameon=False, ncols=2, fontsize=8)
    _style(ax)

    x = np.arange(len(trajectory))
    baseline, explicit = trajectory.baseline_active.astype(float), trajectory.explicit_rule_active.astype(float)
    bx.plot(x, baseline, color=OCHRE, marker='o', ms=3.4, lw=1.35, label='Baseline')
    bx.plot(x, explicit, color=MUTED, marker='s', ms=3.4, lw=1.35, label='Explicit status')
    peak = baseline.max()
    if peak > 0:
        bx.axhline(.9 * peak, color=TEAL, ls='--', lw=.9, label='90% of baseline peak')
    for index in x[trajectory.explicit_rule_active.isna()]:
        bx.axvspan(index - .5, index + .5, color=GRID, alpha=.65, lw=0, zorder=0)
    ticks = x[::max(1, len(x) // 6)]
    bx.set_xticks(ticks, trajectory.month.iloc[ticks], rotation=22)
    bx.set_ylabel('Active strategies')
    bx.set_title(f'B  {county_name} reporting trajectory', loc='left', fontweight='bold', color=INK, fontsize=11)
    bx.yaxis.set_major_locator(MaxNLocator(integer=True))
    bx.legend(loc='upper center', bbox_to_anchor=(.5, -.16), frameon=False, ncols=2, fontsize=8)
    _style(bx)
    return _png(figure)


def runtime(data):
    figure = Figure(figsize=(10.8, 3.8), layout='constrained')
    ax = figure.subplots()
    steps = data.step.unique().tolist()
    for run, color in (('First measured run', OCHRE), ('Repeat in this session', TEAL)):
        shown = data.loc[data.run.eq(run) & data.seconds.gt(0)]
        positions = shown.step.map(steps.index) + (.11 if run.startswith('First') else -.11)
        if shown.empty:
            continue
        ax.scatter(shown.seconds, positions, color=color, s=41, linewidth=.55, edgecolor='white', label=run, zorder=3)
        for seconds, y in zip(shown.seconds, positions):
            value = f'{seconds:.3f}' if seconds < 1 else f'{seconds:.1f}'
            ax.annotate(f'{value} s', (seconds, y), xytext=(7, 0), textcoords='offset points', fontsize=8, va='center')
    ax.set(yticks=range(len(steps)), yticklabels=steps, xlabel='Elapsed seconds (log scale)')
    positive = data.loc[data.seconds.gt(0), 'seconds']
    if not positive.empty:
        ax.set_xscale('log')
        ax.set_xlim(positive.min() / 2, positive.max() * 3)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncols=2, frameon=False, fontsize=8)
    ax.set_ylim(len(steps) - .55, -.55)
    _style(ax, grid='x')
    return _png(figure)
