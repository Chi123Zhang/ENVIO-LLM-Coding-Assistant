"""Readable H1d evidence PDF rendered from the active research session."""

from html import escape
from io import BytesIO
from pathlib import Path

from matplotlib import get_data_path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

from .sequencing_evidence import METHODS


_INK = colors.HexColor('#17283a')
_MUTED = colors.HexColor('#536476')
_TEAL = colors.HexColor('#116b65')
_RULE = colors.HexColor('#dce5e8')
_PALE = colors.HexColor('#eef6f4')
_DASHES = str.maketrans({'‐': '-', '‑': '-', '–': '-', '—': '-'})


def _styles():
    fonts = Path(get_data_path()) / 'fonts' / 'ttf'
    normal, bold = 'H1dSans', 'H1dSansBold'
    if normal not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(normal, str(fonts / 'DejaVuSans.ttf')))
    if bold not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(bold, str(fonts / 'DejaVuSans-Bold.ttf')))
    body = ParagraphStyle('Body', fontName=normal, fontSize=9.7, leading=14, textColor=_INK, spaceAfter=5)
    return dict(
        body=body,
        title=ParagraphStyle('Title', parent=body, fontName=bold, fontSize=24, leading=28, spaceAfter=8),
        summary=ParagraphStyle('Summary', parent=body, fontSize=10.5, leading=15, textColor=_INK, spaceAfter=7),
        heading=ParagraphStyle('Section', parent=body, fontName=bold, fontSize=12, leading=15, textColor=_TEAL,
                               spaceBefore=13, spaceAfter=6, keepWithNext=True),
        note=ParagraphStyle('Note', parent=body, fontSize=8.1, leading=11.5, textColor=_MUTED),
        cell=ParagraphStyle('Cell', parent=body, fontSize=8.2, leading=11, spaceAfter=0),
        table_head=ParagraphStyle('Table head', parent=body, fontName=bold, fontSize=8.2, leading=11, spaceAfter=0),
        ref=ParagraphStyle('Reference', parent=body, fontSize=8.1, leading=11.5, textColor=_MUTED, spaceAfter=2),
        quote=ParagraphStyle('Quote', parent=body, leftIndent=9, spaceAfter=8),
    )


def _line(value, style):
    return Paragraph(escape(str(value).translate(_DASHES)), style)


def _number(value):
    return f'{value:.4f}' if pd.notna(value) else '—'


def _statistics(comparison, styles):
    headings = ('Tracker measure', 'Counties', 'Spearman ρ', 'Exact p', 'Holm p')
    entries = [[_line(value, styles['table_head']) for value in headings]]
    for row in comparison.itertuples(index=False):
        values = (row.measure, row.counties, _number(row.rho), _number(row.p_permutation),
                  _number(row.p_holm_exact))
        entries.append([_line(value, styles['cell']) for value in values])
    table = Table(entries, colWidths=[264, 57, 79, 62, 62], repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), _PALE),
        ('LINEBELOW', (0, 0), (-1, -1), .45, _RULE),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return table


def _footer(canvas, doc):
    canvas.setStrokeColor(_RULE)
    canvas.line(doc.leftMargin, 32, doc.leftMargin + doc.width, 32)
    canvas.setFillColor(_MUTED)
    canvas.setFont('H1dSans', 8)
    canvas.drawString(doc.leftMargin, 20, 'ORCCA  |  H1d evidence report')
    canvas.drawRightString(doc.leftMargin + doc.width, 20, str(doc.page))


def h1d_report(result, comparison):
    """Return a self-contained PDF with current statistical estimates and cited findings."""
    styles = _styles()
    summary, heading, note, body = (styles[key] for key in ('summary', 'heading', 'note', 'body'))
    conclusion, case = result['conclusion'], result['review_case']
    target = f'Strategy {case["slot"]}' if case else 'County-wide search'
    month = result['meeting_month'] or 'All uploaded meeting months'
    items = [
        _line('H1d evidence report', styles['title']),
        _line(f'{result["county"]}  |  {target}  |  {month}', note),
        _line('Meeting evidence conclusion', heading),
        _line(conclusion['observation'], summary),
        _line('Tracker start-date review', heading),
    ]
    if months := conclusion.get('tracker_start_months'):
        items.append(_line(f'Tracker start month(s)  |  {", ".join(months)}', note))
    items.extend([
        _line(conclusion['timing'], body),
        _line('H1d statistical results', heading),
        _statistics(comparison, styles),
        _line('County-level Tracker estimates use two-sided exact permutation tests. Holm adjustment covers '
              'opening share and the two exploratory fixed-window counts.', note),
        _line('Source quotations', heading),
    ])
    if not conclusion['evidence']:
        items.append(_line('The current search returned no quotation for the automated conclusion.', body))
    for item in conclusion['evidence']:
        methods = ', '.join(METHODS[method] for method in item['retrieval_methods'])
        date = item['meeting_date'] or 'Meeting date unavailable'
        source = (f'{item["source_file"]}  |  {date}  |  page {item["page"]}, '
                  f'excerpt starts at line {item["line_start"]}  |  {methods}')
        items.append(KeepTogether([_line(source, styles['ref']), _line(item['quote'], styles['quote'])]))
    items.extend([
        _line('Retrieval scope', heading),
        _line(f'{result["in_scope_files"]} meeting PDFs in scope  |  {result["scoped_chunks"]} indexed passages', note),
    ])
    for method, search in result['results'].items():
        items.append(_line(f'{METHODS[method]}  |  {len(search["citations"])} retrieved passages', note))
    output = BytesIO()
    document = SimpleDocTemplate(output, title='H1d evidence report', author='ORCCA Research Workspace',
                                 pagesize=(612, 792), leftMargin=44, rightMargin=44,
                                 topMargin=36, bottomMargin=42, pageCompression=1)
    document.build(items, onFirstPage=_footer, onLaterPages=_footer)
    return output.getvalue()
