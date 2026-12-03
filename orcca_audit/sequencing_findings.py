"""Extract source-backed H1d findings from the current meeting search."""

from datetime import date
import re


_OEND = re.compile(r'\b(?:naloxone|narcan|oend|overdose (?:education|prevention|reversal))\b', re.I)
_DELIVERY = re.compile(
    r'\b(?:provided|providing|distributed|distributing|dispensed|delivered|delivering|handed out|'
    r'held|hosting|hosted|conducted|conducting|trained|were training|offered|offering|operating)\b', re.I)
_START = re.compile(r'\b(?:began|started|launched|commenced|first (?:provided|distributed|offered|held))\b', re.I)
_CHANGE = re.compile(r'\b(?:resumed|restarted|paused|suspended|discontinued|stopped)\b', re.I)
_UNCERTAIN = re.compile(
    r"\b(?:plan(?:s|ned|ning)? to|intend(?:s|ed)? to|hope(?:s|d)? to|propos(?:e|ed|es) to|"
    r"aim(?:s|ed)? to|whether|will|would|could|should|may(?!\s+\d)|might|if|"
    r"not yet|not|never|no longer|no one|(?:did|does|was|were|has|have)n['’]t)\b", re.I)
_DISCUSSION = re.compile(r'\b(?:discuss\w*|plan\w*|consider\w*|explor\w*|talk\w*)\b', re.I)
_MODE = re.compile(r'\b(?:in[- ]person|face[- ]to[- ]face|virtual(?:ly)?|online|pop[- ]ups?)\b', re.I)
_ACTIVITIES = (
    ('training', re.compile(r'\btrain(?:ing|ed)\b', re.I)),
    ('overdose education', re.compile(r'\boverdose education\b', re.I)),
    ('naloxone distribution', re.compile(r'\b(?:distribut\w*|dispensed|handed out)\b', re.I)),
)
_MONTHS = dict(zip(
    'january february march april may june july august september october november december'.split(),
    range(1, 13), strict=True))
_DATE = re.compile(
    rf'\b(?:in|on|since)\s+(?:(?P<iso>20\d{{2}}-(?:0[1-9]|1[0-2]))(?:-\d{{2}})?|'
    rf"(?P<month>{'|'.join(_MONTHS)})\s+(?:(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+)?(?P<year>20\d{{2}}))\b",
    re.I)
_BOUNDARY = re.compile(r'[;,]|\b(?:and|but|then|after|before|until|because)\b', re.I)
_GENERIC = set(('about access across active community county harm health high increase naloxone narcan '
                'oend opioid overdose partner partners partnership people population populations prevention '
                'public regular strategy task team these through training using which with').split())


def _case_phrases(case):
    phrases = set()
    for field in ('strategy', 'setting', 'description'):
        words = re.findall(r"[a-z]+", case.get(field, '').casefold())
        phrases.update(f'{left} {right}' for left, right in zip(words, words[1:])
                       if min(len(left), len(right)) > 3 and not {left, right} & _GENERIC)
    return phrases


def _start_month(sentence, start):
    matches = list(_DATE.finditer(sentence))
    if len(matches) != 1:
        return None
    match = matches[0]
    before = match.end() <= start.start()
    between = sentence[match.end():start.start()] if before else sentence[start.end():match.start()]
    if len(between) > 90 or (before and not re.fullmatch(r'[ ,]*(?:we|they|the [a-z ]+?)?\s*', between, re.I)):
        return None
    if not before and _BOUNDARY.search(between):
        return None
    if match['iso']:
        return match['iso']
    year, month = int(match['year']), _MONTHS[match['month'].lower()]
    try:
        return date(year, month, int(match['day'] or 1)).isoformat()[:7]
    except ValueError:
        return None


def _statements(searches, phrases):
    statements = {}
    for method, search in searches.items():
        for rank, passage in enumerate(search['citations'], 1):
            for sentence in re.split(r'(?<=[.!?])\s+', ' '.join(passage['text'].split())):
                if not _OEND.search(sentence) or sentence.endswith('?'):
                    continue
                start, change, delivery = _START.search(sentence), _CHANGE.search(sentence), _DELIVERY.search(sentence)
                action = start or change or delivery
                if not action or _UNCERTAIN.search(sentence[:action.end()]) or _UNCERTAIN.search(
                        sentence[action.end():action.end() + 24]):
                    continue
                if not _OEND.search(sentence[max(0, action.start() - 55):action.end() + 110]):
                    continue
                if (start or change) and _DISCUSSION.search(sentence[action.end():action.end() + 55]):
                    continue
                normalized = ' '.join(re.findall('[a-z]+', sentence.casefold()))
                matched = sorted(phrase for phrase in phrases if f' {phrase} ' in f' {normalized} ')
                month = _start_month(sentence, start) if start else None
                key = passage['source_file'], sentence
                if key in statements:
                    methods = statements[key]['retrieval_methods']
                    if method not in methods:
                        methods.append(method)
                    continue
                mode_match = _MODE.search(sentence)
                mode = mode_match.group(0).lower().replace('pop up', 'pop-up') if mode_match else ''
                statements[key] = dict(
                    kind='Start reported' if start else 'Delivery change reported' if change else 'Delivery reported',
                    quote=sentence, delivery_mode=mode, start_month=month, tracker_terms=matched,
                    activities=[label for label, pattern in _ACTIVITIES if pattern.search(sentence)],
                    source_file=passage['source_file'], meeting_date=passage.get('meeting_date'),
                    page=passage['page'], line_start=passage['line_start'], retrieval_methods=[method],
                    rank=rank)
    return sorted(statements.values(), key=lambda item: (not item['tracker_terms'], not item['start_month'],
                  not item['delivery_mode'], item['rank']))


def meeting_conclusion(result, case):
    """Assemble a conclusion from explicit statements and retain their original locators."""
    cases = _statements(result['results'], _case_phrases(case) if case else set())
    evidence = cases[:3]
    if evidence:
        first = evidence[0]
        kind = {'Start reported': 'an OEND start', 'Delivery change reported': 'a change in OEND delivery',
                'Delivery reported': 'OEND delivery'}[first['kind']]
        observation = f"The retrieved meeting passage reports {kind}."
        detail = [first['delivery_mode'], ' and '.join(first['activities'])]
        if any(detail):
            observation += ' It describes ' + ' '.join(part for part in detail if part) + '.'
        if first['tracker_terms']:
            observation += f" The wording “{first['tracker_terms'][0]}” also appears in the Tracker record."
    elif not result['in_scope_files']:
        observation = 'The current county and meeting-month scope contains no readable uploaded meeting PDFs.'
    elif not any(run['citations'] for run in result['results'].values()):
        observation = 'The selected retrieval returned no meeting passages. The evidence conclusion is unavailable.'
    else:
        observation = 'The retrieved passages provide no explicit statement of OEND delivery, start or change.'

    if case is None:
        return dict(observation=observation, timing='Choose a Tracker review case to compare its reported start month.',
                    evidence=evidence)
    baseline = case['reported_start_months']
    explicit = sorted({item['start_month'] for item in cases if item['start_month'] and item['tracker_terms']})
    if not explicit:
        timing = ('The retrieved text leaves the start month unresolved for this Tracker strategy. '
                  'The meeting date records when the activity was discussed.')
    elif len(explicit) > 1:
        timing = ('Related passages report different start months, '
                  + ', '.join(explicit) + '. Review which activity each date describes.')
    elif explicit[0] in baseline:
        timing = (f'A related passage explicitly reports {explicit[0]}, consistent with a Tracker month. '
                  'Review the activity and delivery format before accepting the date.')
    else:
        timing = (f'A related passage explicitly reports {explicit[0]}. Compare the activity and delivery format '
                  'with the Tracker strategy before resolving its date.')
    dates = [item for item in cases if item['start_month'] and item['tracker_terms'] and item not in evidence]
    return dict(observation=observation, timing=timing, tracker_start_months=baseline, candidate_start_months=explicit,
                evidence=evidence + dates[:max(0, 5 - len(evidence))])
