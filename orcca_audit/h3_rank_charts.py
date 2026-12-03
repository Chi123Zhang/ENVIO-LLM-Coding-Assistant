"""Downloadable H3 figures computed from the current session's analysis."""

from io import BytesIO

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np


INK = '#17283a'
MUTED = '#526273'
GRID = '#e4e9ed'
TEAL = '#116b65'
ORANGE = '#a25624'


def _png(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format='png', dpi=155, facecolor='white')
    return buffer.getvalue()


def _axis(ax, title):
    ax.set_title(title, loc='left', color=INK, fontweight='bold', fontsize=11)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis='x', color=GRID)
    ax.set_axisbelow(True)


def pathway(coverage, paths):
    figure = Figure(figsize=(10, 4.0), layout='constrained')
    timeline, estimates = figure.subplots(2, 1, gridspec_kw={'height_ratios': [1, 2.4]})
    timeline.set_axis_off()
    stages = (
        (.16, 'Coalition attendance', 'Approval months 1–3'),
        (.50, 'OEND strategy starts', 'Approval months 4–6'),
        (.84, 'Later death counts', 'Approval months 7–9'),
    )
    for x, measure, period in stages:
        timeline.text(x, .67, measure, ha='center', color=INK, fontsize=11, fontweight='bold')
        timeline.text(x, .14, period, ha='center', color=MUTED, fontsize=9)
    for x, column in ((.33, 'first_link'), (.67, 'second_link')):
        timeline.text(x, .56, '→', ha='center', color=TEAL, fontsize=18)
        timeline.text(x, .13, f'{coverage[column].sum()} counties', ha='center', color=MUTED, fontsize=8)

    _axis(estimates, 'Full indirect paths with recorded attendance')
    estimates.set_xlabel('Indirect-path ratio with 95% county-jackknife interval')
    estimates.axvline(1, color=MUTED, lw=1, ls='--')
    estimates.set_yticks(range(len(paths)), paths.menu)
    estimates.set_ylim(len(paths) - .5, -.5)
    usable = paths[['ratio', 'low', 'high']].to_numpy(dtype=float, na_value=np.nan)
    limits = usable[np.isfinite(usable) & (usable > 0)]
    center_low, center_high = (min(1., limits.min()), max(1., limits.max())) if limits.size else (.7, 1.4)
    if center_high / center_low >= 4:
        estimates.set_xscale('log')
        estimates.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    else:
        estimates.xaxis.set_major_locator(MaxNLocator(nbins=6))
    estimates.set_xlim(center_low / 1.07, center_high * 1.07)
    for row, (ratio, low, high) in enumerate(usable):
        if np.isfinite(ratio) and ratio > 0:
            estimates.plot(ratio, row, 'o', color=TEAL, zorder=3)
            if np.isfinite(low) and np.isfinite(high) and 0 < low <= high:
                estimates.hlines(row, low, high, color=TEAL, lw=2)
            else:
                estimates.text(.98, row, 'Interval unavailable', transform=estimates.get_yaxis_transform(),
                               va='center', ha='right', color=MUTED, fontsize=8)
        else:
            estimates.text(1, row, 'Estimate unavailable', va='center', ha='center', color=MUTED, fontsize=9)
    return _png(figure)


def sensitivity(draws, envelope):
    figure = Figure(figsize=(10, 3.45), layout='constrained')
    attendance, mortality = figure.subplots(1, 2)
    for ax, title in ((attendance, 'Attendance → strategy starts'), (mortality, 'Strategy starts → later mortality')):
        _axis(ax, title)
        ax.set(xlim=(-1.04, 1.04), xlabel='Spearman ρ')
        ax.axvline(0, color=MUTED, lw=1, ls='--')
    ranks = draws.rho.dropna()
    if ranks.empty:
        attendance.text(.5, .55, 'Rank estimate unavailable', ha='center', transform=attendance.transAxes, color=MUTED)
    else:
        attendance.hist(ranks, bins=np.linspace(-1, 1, 21), weights=np.ones(len(ranks)) / len(ranks),
                        color=TEAL, edgecolor='white')
        attendance.set_ylabel('Share of estimates')
        attendance.yaxis.set_major_formatter(PercentFormatter(1))

    possible = envelope.rho.dropna()
    mortality.set(ylim=(-.5, .5), yticks=[])
    if possible.empty:
        mortality.text(.5, .55, 'Feasible rank range unavailable', ha='center',
                       transform=mortality.transAxes, color=MUTED)
    else:
        low, high = possible.min(), possible.max()
        mortality.hlines(0, low, high, color=ORANGE, lw=5)
        mortality.scatter([low, high], [0, 0], color=ORANGE, zorder=3)
        mortality.text((low + high) / 2, .16, f'{low:.3f} to {high:.3f}', ha='center', color=INK)
        mortality.text(.5, .20, 'Feasible range for the reported death-count bounds',
                       ha='center', transform=mortality.transAxes, color=MUTED, fontsize=8)
    return _png(figure)


def evidence_coverage(attendance, checks):
    counties = sorted(attendance.county.unique())
    figure = Figure(figsize=(9.5, max(3, .46 * len(counties) + 1.55)), layout='constrained')
    ax = figure.subplots()
    ax.set(xlim=(-.5, 2.5), ylim=(max(len(counties), 1) - .5, -.5),
           xticks=[0, 1, 2], yticks=range(len(counties)))
    ax.set_xticklabels(['Approval month +1', 'Approval month +2', 'Approval month +3'])
    ax.set_yticklabels(counties)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    colors = {'Recorded attendance': '#bfdfd1', 'Donor estimate': '#f6dfaa', 'Missing, no estimate': '#e9edf0'}
    candidate = {(item['county'], item['month']) for item in checks if item['citations']}
    row_index = {county: row for row, county in enumerate(counties)}
    for item in attendance.itertuples():
        x, y = item.months_after_approval - 1, row_index[item.county]
        status = ('Donor estimate' if item.donor_estimate else 'Missing, no estimate'
                  if np.isnan(item.attendance) else 'Recorded attendance')
        ax.add_patch(Rectangle((x - .475, y - .45), .95, .9, facecolor=colors[status]))
        ax.text(x, y, item.attendance_month, ha='center', va='center', fontsize=9, color=INK)
        if (item.county, item.attendance_month) in candidate:
            ax.plot(x + .33, y, 'D', color=TEAL, ms=5)
    legend = [Patch(facecolor=color, label=label) for label, color in colors.items()]
    legend.append(Line2D([], [], ls='', marker='D', color=TEAL, label='Source passage awaiting review'))
    ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, -.08),
              ncols=2, frameon=False, fontsize=8.5)
    if not counties:
        ax.text(1, 0, 'Attendance months unavailable', ha='center', va='center', color=MUTED)
    return _png(figure)
