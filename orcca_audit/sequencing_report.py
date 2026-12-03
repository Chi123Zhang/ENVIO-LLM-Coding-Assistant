"""Standalone, readable H1d reports built from the current private session."""

from html import escape

import pandas as pd

from .sequencing_evidence import METHODS


_STYLES = """
  :root { color-scheme: light; }
  body { margin: 0; background: #f4f7f8; color: #17283a;
         font: 15px/1.55 system-ui, sans-serif; }
  main { max-width: 860px; margin: 34px auto; padding: 36px;
         background: white; border-top: 5px solid #116b65; }
  h1, h2 { line-height: 1.2; } h1 { margin: .2em 0; font-size: 2.1rem; }
  h2 { margin: 1.6em 0 .45em; font-size: 1.25rem; } p { margin: .55em 0; }
  .meta, .note { color: #526273; }
  .finding { background: #eef8f5; padding: 1em 1.1em; border-left: 4px solid #116b65; }
  .finding p:first-child { margin-top: 0; } .finding p:last-child { margin-bottom: 0; }
  .table { overflow-x: auto; } table { width: 100%; border-collapse: collapse; }
  th, td { text-align: left; padding: .55em .55em; border-bottom: 1px solid #e4e9ed; }
  th { background: #f1f4f6; } td + td, th + th { white-space: nowrap; }
  article { margin-top: 1em; border-bottom: 1px solid #e4e9ed; padding-bottom: .7em; }
  article p { overflow-wrap: anywhere; } blockquote { margin: .5em 0 .5em 1em; }
  details { margin-top: 1em; } summary { cursor: pointer; font-weight: 600; }
  @media (max-width: 600px) { main { margin: 0; padding: 20px; } }
  @media print { body { background: white; } main { margin: 0; padding: 0; }
                 article, tr { break-inside: avoid; } h2 { break-after: avoid; } }
"""


def _number(value):
    return f'{value:.4f}' if pd.notna(value) else '—'


def _statistics(comparison):
    rows = ''.join(
        f'<tr><td>{escape(row.measure)}</td><td>{row.counties}</td><td>{_number(row.rho)}</td>'
        f'<td>{_number(row.p_permutation)}</td><td>{_number(row.p_holm_exact)}</td></tr>'
        for row in comparison.itertuples(index=False))
    return (
        '<h2>H1d statistical results</h2><div class="table"><table><thead><tr>'
        '<th scope="col">Tracker measure</th><th scope="col">Counties</th><th scope="col">Spearman ρ</th>'
        '<th scope="col">Exact p</th><th scope="col">Holm p</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
        '<p class="note">The estimates use county-level Tracker measurements and two-sided exact permutation tests. '
        'Holm adjustment covers opening share and the two exploratory fixed-window counts.</p>')


def _source_quotes(items):
    if not items:
        return '<p>The current search did not produce a quotation for the automated conclusion.</p>'
    cards = []
    for item in items:
        methods = ', '.join(METHODS[method] for method in item['retrieval_methods'])
        date = item['meeting_date'] or 'Meeting date unavailable'
        cards.append(
            f'<article><strong>{escape(item["kind"])}</strong><p class="meta">'
            f'{escape(item["source_file"])} · {escape(date)} · page {item["page"]} · '
            f'excerpt starts at line {item["line_start"]} · {escape(methods)}</p>'
            f'<blockquote>{escape(item["quote"])}</blockquote></article>')
    return ''.join(cards)


def h1d_report(result, comparison):
    conclusion = result['conclusion']
    case = result['review_case']
    county = escape(result['county'])
    target = f'Strategy {case["slot"]}' if case else 'County-wide search'
    month = escape(result['meeting_month']) if result['meeting_month'] else 'All uploaded meeting months'
    tracker_months = ', '.join(conclusion.get('tracker_start_months', ()))
    tracker = f'<p>Tracker start month(s) · {escape(tracker_months)}</p>' if tracker_months else ''
    methods = ''.join(
        f'<li><strong>{escape(METHODS[method])}</strong> · {len(search["citations"])} retrieved passages</li>'
        for method, search in result['results'].items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H1d evidence report · {county}</title><style>{_STYLES}</style></head>
<body><main>
<h1>H1d evidence report</h1>
<p class="meta">{county} · {target} · {month}</p>
<h2>Meeting evidence conclusion</h2>
<div class="finding"><p>{escape(conclusion["observation"])}</p>
<p><strong>Tracker start-date review</strong></p>{tracker}<p>{escape(conclusion["timing"])}</p></div>
{_statistics(comparison)}
<h2>Source quotations</h2>{_source_quotes(conclusion["evidence"])}
<h2>Retrieval methods</h2>
<p>{result["in_scope_files"]} meeting PDFs in scope · {result["scoped_chunks"]} indexed passages</p>
<ul>{methods}</ul>
<details><summary>Search question</summary><p>{escape(result["query"])}</p></details>
</main></body></html>"""
