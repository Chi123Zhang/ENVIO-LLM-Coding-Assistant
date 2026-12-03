"""Session-scoped auxiliary files and traceable retrieval for the H3 rank analysis."""

from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

import pandas as pd

from .engine import AuditError
from .h3_attendance_evidence import parse_pdf
from .h3_evidence_memory import MAX_BYTES, MAX_FILES, VERSION, cached_search, fingerprint, parse_support

SOURCE_TYPES = {'.pdf', '.docx', '.txt'}
MAPPING_COLUMNS = {'source_file','county','document_type','document_date'}
ATTENDANCE_QUERY = 'coalition meeting explicit total attendance people present participant headcount roll call sign in'


def expand(uploads):
    files, total = [], 0

    def check(size):
        nonlocal total
        total += size
        if len(files) >= MAX_FILES or total > MAX_BYTES:
            raise AuditError('Use up to 300 supporting documents and 200 MB total, including ZIP contents.')

    for name, data in uploads:
        if PurePosixPath(name).suffix.lower() != '.zip':
            check(len(data))
            files.append((name,data))
            continue
        try:
            with ZipFile(BytesIO(data)) as bundle:
                for item in bundle.infolist():
                    path = PurePosixPath(item.filename)
                    if item.is_dir() or path.suffix.lower() not in SOURCE_TYPES or '__MACOSX' in path.parts:
                        continue
                    check(item.file_size)
                    if item.file_size > 20*1024*1024:
                        raise AuditError(f'{path.name} exceeds the individual 20 MB source limit.')
                    files.append((path.name,bundle.read(item)))
        except (BadZipFile, RuntimeError, NotImplementedError) as error:
            raise AuditError(f'Cannot read ZIP source {name}.') from error
    if uploads and not files:
        raise AuditError('The upload contains no PDF, DOCX or TXT documents.')
    return files


def _mapping(raw):
    if not raw:
        return {}
    table = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    if not MAPPING_COLUMNS.issubset(table) or table.source_file.duplicated().any():
        raise AuditError('Use a unique source_file, county, document_type and document_date for each mapped source.')
    return table.set_index('source_file').to_dict('index')


def _parse(name, data, counties, info):
    if not info and PurePosixPath(name).suffix.lower() == '.pdf':
        try:
            return [dict(doc, document_type='meeting', locator_kind='page') for doc in parse_pdf(name,data,counties)]
        except (AuditError, ValueError):
            pass
    matches = [c for c in counties if re.search(rf'(?<![A-Za-z]){re.escape(c)}(?![A-Za-z])', name, re.I)]
    county = info.get('county') or (matches[0] if len(matches)==1 else '')
    kind = info.get('document_type') or 'supporting_document'
    date = info.get('document_date','')
    docs = parse_support(name,data,county,counties,'supporting_document' if kind=='meeting' else kind,date)
    if kind=='meeting' and not date:
        raise AuditError('The meeting date is required when mapping a meeting document.')
    if kind=='meeting':
        return [dict(doc, document_type='meeting', month=doc['document_date'][:7], meeting_date=doc['document_date'],
                     scope_basis='Uploaded meeting metadata') for doc in docs]
    return docs


def index(uploads, metadata, counties, cache):
    mapping = _mapping(metadata)
    documents, inventory = [], []
    seen = set()
    for name,data in expand(uploads):
        digest = sha256(data).hexdigest()
        key = fingerprint([VERSION,'h3-rank',name,digest,counties,mapping.get(name,{})])
        if digest in seen:
            inventory.append(dict(file=name, status='Duplicate content'))
            continue
        seen.add(digest)
        try:
            reused = key in cache
            if not reused:
                docs = _parse(name,data,counties,mapping.get(name,{}))
                if not docs:
                    raise AuditError('No extractable text found.')
                cache[key] = docs
            documents.extend(cache[key])
            inventory.append(dict(file=name, status='Indexed', chunks=len(cache[key]), parse_reused=reused))
        except Exception as error:
            inventory.append(dict(file=name, status='Excluded', reason=str(error)[:200]))
    return documents, inventory


def review_gaps(gaps, docs, cache):
    scoped = {}
    for document in docs:
        if document.get('meeting_date'):
            scoped.setdefault((document['county'], document['month']), []).append(document)
    checks = []
    for gap in gaps.itertuples():
        configured = scoped.get((gap.county, gap.attendance_month),[])
        ranked = cached_search(ATTENDANCE_QUERY, configured, cache, top_k=3)
        checks.append(dict(county=gap.county, month=gap.attendance_month,
                           matching_files=len({doc['source_file'] for doc in configured}),
                           status='Requires source review' if ranked['citations'] else 'No passage in the supplied scope',
                           citations=ranked['citations']))
    return checks


def answer_from_evidence(question, docs, cache):
    # Bound neural work by ranking a lexical shortlist, while preserving file locators.
    lexical = cached_search(question,docs,cache,top_k=24)
    shortlist = [{key:value for key,value in item.items() if key!='score'} for item in lexical['citations']]
    if not shortlist:
        return dict(lexical,citations=[])
    result = cached_search(question,shortlist,cache,top_k=4,backend='hybrid_rrf')
    return result if result['citations'] else dict(lexical,citations=lexical['citations'][:4])
