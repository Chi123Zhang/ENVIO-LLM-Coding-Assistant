"""Plot rate ratios and available intervals for matched and sensitivity fits."""

from io import BytesIO

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def forest(data, *, label, series=None, xlabel):
    usable = data.loc[data.estimate.notna() & np.isfinite(data.estimate.astype(float)) & data.estimate.gt(0)]
    if usable.empty:
        return None
    labels = data[label].unique().tolist()
    groups = list(usable.groupby(series, sort=False)) if series else [('', usable)]
    figure = Figure(figsize=(10.2, max(2.6, 1.6 + .45 * len(labels))), layout='constrained')
    ax = figure.subplots()
    for index, (name, rows) in enumerate(groups):
        color = ('#116b65', '#a25624', '#526273')[index % 3]
        y = rows[label].map(labels.index) + .23 * (index - (len(groups) - 1) / 2)
        ax.scatter(rows.estimate, y, color=color, edgecolor='white', linewidth=.6, s=48, zorder=3, label=name)
        intervals = rows.low.gt(0) & np.isfinite(rows.high.astype(float))
        ax.hlines(y[intervals], rows.low[intervals], rows.high[intervals], colors=color, linewidth=1.6, zorder=2)
    ax.axvline(1, color='#526273', linestyle='--', linewidth=.9)
    ax.set(xscale='log', yticks=list(range(len(labels))), yticklabels=labels, xlabel=xlabel)
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5), numticks=9))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:.2g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#dce4eb')
    ax.grid(axis='y', color='#e4e9ed', linewidth=.8)
    if series:
        ax.legend(frameon=False, ncols=len(groups), loc='upper center', bbox_to_anchor=(.5, -.14))
    buffer = BytesIO()
    figure.savefig(buffer, format='png', dpi=155, facecolor='white')
    return buffer.getvalue()
