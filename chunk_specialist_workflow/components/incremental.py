"""Incremental structured meeting state for the summary replay experiment."""
import json
import re
from itertools import groupby

from receiver_kv_workflow.prompts import SUMMARY_REQUEST


HEADINGS = {
    'context': 'Key Context',
    'decisions': 'Decisions',
    'actions': 'Action Items',
    'open_issues': 'Open Issues',
}


def empty_state():
    return {section: [] for section in HEADINGS}


def ranges(ids):
    """Represent contiguous block IDs without changing their order or membership."""
    pieces = []
    for _, group in groupby(enumerate(ids), lambda pair: pair[1] - pair[0]):
        seq = [value for _, value in group]
        pieces.append(str(seq[0]) if len(seq) == 1 else f'{seq[0]}-{seq[-1]}')
    return ','.join(pieces)


def update_request(state, report, history, total):
    window = report['window']
    provenance = [
        dict(window=r['window'], primary=ranges(r.get('primary_block_ids', [])),
             supplementary=ranges(r.get('supplement_block_ids', [])))
        for r in history
    ]
    return (
        SUMMARY_REQUEST + '\n'
        f'Incrementally update the meeting state using window {window + 1} of {total}. '
        'The supplied source KV belongs to the current window and its related supplementary blocks. '
        'Read the previous state and the new local report as unverified notes. '
        'Keep previously supported facts, even if they are absent from this window. '
        'Add new supported facts; update a previous decision or action only when the evidence supports '
        'a revision, resolution or changed responsibility. Merge repeated assertions and remove '
        'resolved or duplicated issues. Preserve partial decisions and their remaining dependencies. '
        'Block numbers indicate original source order. Supplementary evidence may precede or follow '
        'the primary window. Do not equate window order with the order of every source assertion. '
        'Retain the source window IDs supporting each item in its windows field, using only window IDs '
        'that have been processed. These are provenance hints; do not invent exact source positions. '
        'Maintain one complete, concise state rather than a log of all previous statements. '
        'Keep distinct owners, numbers, dates, conditions, negations and final or provisional statuses. '
        'Return one JSON object with exactly four keys context, decisions, actions, open_issues. '
        'Each value is a list of objects with text (one concise bullet in the source language) and '
        'windows (supporting zero-based window numbers). Use an empty list for an empty section. '
        'Return the complete updated state, including unchanged items. Return JSON only.\n'
        'BEGIN WINDOW PROVENANCE\n' + json.dumps(provenance, ensure_ascii=False) +
        '\nEND WINDOW PROVENANCE\nBEGIN PREVIOUS STATE\n' + json.dumps(state, ensure_ascii=False) +
        '\nEND PREVIOUS STATE\nBEGIN NEW REPORT\n' + report['report'] + '\nEND NEW REPORT'
    )


def parse_state(answer, known_windows):
    content = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', answer.strip(), flags=re.IGNORECASE)
    state = json.loads(content)
    if not isinstance(state, dict) or set(state) != set(HEADINGS):
        raise ValueError('Expected JSON with context, decisions, actions and open_issues')
    result = empty_state()
    for section, items in state.items():
        if not isinstance(items, list):
            raise ValueError(f'{section} must be a list')
        seen = {}
        for item in items:
            if isinstance(item, str):
                text, windows = item.strip(), []
            elif isinstance(item, dict) and isinstance(item.get('text'), str):
                text, windows = item['text'].strip(), item.get('windows', [])
            else:
                raise ValueError(f'Invalid item in {section}')
            if not text:
                continue
            windows = sorted({i for i in windows if type(i) is int and i in known_windows}) if isinstance(windows, list) else []
            if text not in seen:
                seen[text] = dict(text=text, windows=windows)
                result[section].append(seen[text])
            else:
                seen[text]['windows'] = sorted(set(seen[text]['windows']) | set(windows))
    return result


def render_state(state):
    return '\n\n'.join('## ' + heading + '\n' +
                       '\n'.join('- ' + item['text'] for item in state[section])
                       for section, heading in HEADINGS.items())
