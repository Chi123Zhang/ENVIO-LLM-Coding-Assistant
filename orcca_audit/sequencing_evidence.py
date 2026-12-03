"""H1d county-scoped evidence retrieval and date review cases."""

from hashlib import sha256
import re
from time import perf_counter

from .engine import AuditError
from .h3_attendance_evidence import parse_pdf
from .h3_evidence_memory import MAX_BYTES, MAX_FILES, VERSION, cached_search, fingerprint

METHODS = {'bm25': 'BM25', 'hybrid_rrf': 'BM25 + vector search + reranking'}
DEFAULT_QUERY = 'Naloxone distribution or overdose education: implementation partners, first delivery, pause, restart or discontinuation.'


def date_cases(audit):
    """Queue discrepancies between reporting fields without deciding which field is correct."""
    cases = {}
    flagged = audit[audit.date_comparison_agrees.eq(False)]
    for (county, slot), rows in flagged.groupby(['county', 'slot']):
        relevant = rows.sort_values('month')
        labels = list(dict.fromkeys(label for label in relevant.strategy_label if label))
        descriptions = [' '.join(value.split()) for value in relevant.strategy_description if value.strip()]
        settings = list(dict.fromkeys(setting for sector, venue in zip(relevant.sector, relevant.venue)
                                      if (setting := ' · '.join(value for value in (sector, venue) if value))))
        cases[f'{county} · Strategy {slot}'] = dict(county=county, slot=int(slot),
            strategy=' / '.join(labels), setting=' / '.join(settings), description=descriptions[-1] if descriptions else '',
            reported_start_months=sorted(rows.implementation_month.dropna().unique()),
            reported_approval_months=sorted(rows.approval_month.dropna().unique()),
            flagged_reports=len(rows), tracker_rows=rows.tracker_row.astype(int).tolist())
    return cases


def case_query(case):
    return ' '.join(part for part in (
        case['strategy'], case['setting'][:250], case['description'][:450],
        'When did naloxone or Narcan training or distribution begin? Identify the implementing organization and actual delivery, including any pause or restart.',
    ) if part)


def search_meetings(files, counties, county, month, query, backends, parse_memory, search_memory):
    if not 1 <= len(files) <= MAX_FILES or sum(len(raw) for _, raw in files) > MAX_BYTES:
        raise AuditError('Provide one to 300 meeting PDFs, at most 200 MB total.')
    if county not in counties or (month and not re.fullmatch(r'20\d{2}-(?:0[1-9]|1[0-2])', month)):
        raise AuditError('Choose a study county and use YYYY-MM for the optional meeting month.')
    started = perf_counter()
    inventory, documents, current_parses, seen = [], {}, {}, set()
    for name, raw in sorted(files, key=lambda file: file[0]):
        digest = sha256(raw).hexdigest()
        if digest in seen:
            inventory.append(dict(file=name, status='Duplicate PDF', parse_reused=False))
            continue
        cache_key = fingerprint([VERSION, name, digest, sorted(counties)])
        parsed = parse_memory.get(cache_key)
        reused = parsed is not None
        try:
            if not reused:
                parsed = parse_pdf(name, raw, counties)
                if not parsed:
                    raise AuditError('No extractable text found.')
        except Exception as error:
            inventory.append(dict(file=name, status='Excluded', parse_reused=False, reason=str(error)[:180]))
            continue
        seen.add(digest)
        current_parses[cache_key] = parsed
        scoped = [doc for doc in parsed if doc['county'] == county and (not month or doc['month'] == month)]
        inventory.append(dict(file=name, status='In scope' if scoped else 'Outside scope', parse_reused=reused))
        documents.update((doc['chunk_id'], doc) for doc in scoped)
    parse_memory.clear()
    parse_memory.update(current_parses)
    indexing_seconds = perf_counter() - started

    results = {}
    scoped_documents = list(documents.values())
    for method in backends:
        started = perf_counter()
        result = cached_search(query, scoped_documents, search_memory, backend=method)
        results[method] = dict(result, elapsed_seconds=perf_counter() - started)
    return dict(county=county, meeting_month=month, query=query, indexing_seconds=indexing_seconds,
                in_scope_files=sum(row['status'] == 'In scope' for row in inventory),
                indexed_files=len(current_parses), reused_parses=sum(row['parse_reused'] for row in inventory),
                scoped_chunks=len(documents), inventory=inventory, results=results)


def record_timing(history, key, result):
    """Keep the first and latest measured runs for exactly the same inputs."""
    rows = [dict(step='PDF preparation', seconds=result['indexing_seconds'],
                 reused=f"{result['reused_parses']}/{result['indexed_files']} PDFs", status='Completed')]
    for method, run in result['results'].items():
        rows.append(dict(step='Hybrid retrieval' if method == 'hybrid_rrf' else METHODS[method],
                         seconds=run['elapsed_seconds'], reused='Yes' if run.get('memory_reused') else 'No',
                         status='Retrieved' if run['citations'] else run['status'].replace('_', ' ')))
    if key not in history and len(history) >= 24:
        history.pop(next(iter(history)))
    prior = history.get(key, [])
    label = 'Repeat in this session' if prior else 'First measured run'
    history[key] = prior[:len(rows)] + [dict(run=label, **row) for row in rows]
