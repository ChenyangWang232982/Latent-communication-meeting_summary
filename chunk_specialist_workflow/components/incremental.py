"""Incremental structured meeting state for the summary replay experiment."""
import json
import re
from itertools import groupby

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
        f'Incrementally update the meeting state using window {window + 1} of {total}. '
        'The supplied source KV belongs to the current window and its related supplementary blocks. '
        'Read the previous state and the new local report as unverified notes. '
        'Block numbers indicate original source order. Supplementary evidence may precede or follow '
        'the primary window. Do not equate window order with the order of every source assertion. '
        '\nBEGIN WINDOW PROVENANCE\n' + json.dumps(provenance, ensure_ascii=False) +
        '\nEND WINDOW PROVENANCE\nBEGIN NEW REPORT\n' + report['report'] +
        '\nEND NEW REPORT\nBEGIN PREVIOUS STATE\n' + json.dumps(state, ensure_ascii=False) +
        '\nEND PREVIOUS STATE\n'
        'Perform these two steps internally before returning the updated state.\n'
        '1. Preserve valid information. Start from the previous state. Consider every existing item '
        'and carry forward its text and supporting windows by default. Keep earlier decisions, '
        'commitments, owners, dates, quantities, conditions, negations and unresolved matters, even '
        'when the new report does not mention them. Add newly supported important information. '
        'The absence of a topic in the current window is never a reason to discard it. '
        'Do not replace the previous state with a summary of the new report alone.\n'
        '2. Process outdated information. Use the actual source order to determine whether new evidence '
        'explicitly supersedes, corrects or resolves an earlier item. Replace the changed part and '
        'preserve unaffected details. Merge repetitions into one concise item. Remove a resolved issue, '
        'retracted claim or superseded status only when supported by evidence. Keep tentative proposals '
        'and genuine dependencies distinct from confirmed decisions. An assigned task is not proof '
        'that its outcome has been resolved. Avoid conflicting statuses across sections.\n'
        'Keep context for essential background and constraints, decisions for supported outcomes, '
        'actions for explicitly requested or promised future tasks, and open_issues for unresolved matters. '
        'Retain the source window IDs supporting each item in its windows field, using only window IDs '
        'that have been processed. These are provenance hints; do not invent exact source positions. '
        'Keep the state concise by merging duplicate descriptions and shortening less important background '
        'while retaining earlier unique consequential facts. '
        'Return one JSON object with exactly four keys context, decisions, actions, open_issues. '
        'Each value is a list of objects with text (one concise bullet in the source language) and '
        'windows (supporting zero-based window numbers). Use an empty list for an empty section. '
        'Return the complete updated state, including unchanged items. Return JSON only.'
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
