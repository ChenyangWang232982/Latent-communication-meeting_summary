"""Incremental structured meeting state for the summary replay experiment."""
import json
import re
from collections import Counter
from copy import deepcopy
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


def update_request(state, report, history, total, *, delta=False):
    window = report['window']
    provenance = [
        dict(window=r['window'], primary=ranges(r.get('primary_block_ids', [])),
             supplementary=ranges(r.get('supplement_block_ids', [])))
        for r in history
    ]
    base = (
        ('' if delta else SUMMARY_REQUEST + '\n') +
        f'Incrementally update the meeting state using window {window + 1} of {total}. '
        'The supplied source KV belongs to the current window and its related supplementary blocks. '
        'Read the previous state and the new local report as unverified notes. '
        'Keep previously supported facts, even if they are absent from this window. '
        'Add new supported facts; update a previous decision or action only when the evidence supports '
        'a revision, resolution or changed responsibility. Merge repeated assertions and remove '
        'resolved or duplicated issues. Preserve partial decisions and their remaining dependencies. '
        'Block numbers indicate original source order. Supplementary evidence may precede or follow '
        'the primary window. Do not equate window order with the order of every source assertion. '
        'The stored window IDs are provenance hints; do not invent exact source positions. '
        'Maintain one concise state rather than a log of all previous statements. '
        'Keep distinct owners, numbers, dates, conditions, negations and final or provisional statuses. ')
    if delta:
        instructions = (
            'Treat the previous state as persistent memory. Every existing item remains unchanged unless '
            'you explicitly update or remove its ID. Only return changes supported by the new source '
            'evidence. The absence of a topic in this window never justifies removing it. '
            'Use context for essential background, decisions for supported outcomes, actions for real '
            'future commitments, and open_issues for unresolved matters. '
            'Add new distinct facts. Update an existing ID when the new evidence changes its status, '
            'clarifies a condition, or contributes a relevant detail. Preserve all unaffected details '
            'in the updated text. Keep a decision and its distinct unresolved dependency separately. '
            'Remove an ID only when explicitly resolved, retracted, incorrect, or fully duplicated '
            'by another retained item. Do not remove an early proposal before the evidence supports a change. '
            'Use each existing ID at most once in update or remove. Do not output unchanged items. '
            'Return one JSON object: '
            '{"add":[{"section":"decisions","text":"new fact"}],'
            '"update":[{"id":1,"section":"decisions","text":"revised fact","reason":"evidence of revision"}],'
            '"remove":[{"id":2,"reason":"explicitly resolved"}]}. '
            'Allowed sections: context, decisions, actions, open_issues. Use actual existing IDs for '
            'updates and removals. Write each text in the source language as one concise bullet. '
            'Each list may be empty; if no changes, return all three empty arrays. '
            'Return JSON only.\n')
    else:
        instructions = (
        'Retain the source window IDs supporting each item in its windows field, using only window IDs '
        'that have been processed. '
        'Return one JSON object with exactly four keys context, decisions, actions, open_issues. '
        'Each value is a list of objects with text (one concise bullet in the source language) and '
        'windows (supporting zero-based window numbers). Use an empty list for an empty section. '
        'Return the complete updated state, including unchanged items. Return JSON only.\n')
    return (base + instructions +
        'BEGIN WINDOW PROVENANCE\n' + json.dumps(provenance, ensure_ascii=False) +
        '\nEND WINDOW PROVENANCE\nBEGIN PREVIOUS STATE\n' + json.dumps(state, ensure_ascii=False) +
        '\nEND PREVIOUS STATE\nBEGIN NEW REPORT\n' + report['report'] + '\nEND NEW REPORT'
    )


def apply_delta(state, answer, window_id, next_id):
    """Apply explicit edits only. IDs are assigned by the program and never reused."""
    content = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', answer.strip(), flags=re.IGNORECASE)
    operations = json.loads(content)
    if not isinstance(operations, dict) or set(operations) != {'add', 'update', 'remove'}:
        raise ValueError('Expected JSON with add, update and remove arrays')
    if not all(isinstance(value, list) for value in operations.values()):
        raise ValueError('Delta operations must be arrays')
    result = deepcopy(state)
    by_id = {item['id']: (section, item) for section, items in result.items() for item in items}
    occurrences = Counter(op['id'] for action in ('update', 'remove') for op in operations[action]
                          if isinstance(op, dict) and type(op.get('id')) is int)
    audit = []
    for action in ('update', 'remove', 'add'):
        for op in operations[action]:
            valid = isinstance(op, dict)
            if valid and action != 'add':
                item_id = op.get('id')
                valid = type(item_id) is int and item_id in by_id and occurrences[item_id] == 1
            if valid and action != 'remove':
                section, body = op.get('section'), op.get('text')
                valid = (isinstance(section, str) and section in HEADINGS
                         and isinstance(body, str) and bool(body.strip()))
            if valid and action == 'remove':
                valid = isinstance(op.get('reason'), str) and bool(op['reason'].strip())
            entry = dict(action=action, operation=op, valid=bool(valid))
            audit.append(entry)
            if not valid:
                continue
            if action != 'add':
                old_section, old = by_id[item_id]
                result[old_section].remove(old)
            if action == 'remove':
                continue
            body = body.strip()
            prior_windows = old['windows'] if action == 'update' else []
            item_id = op['id'] if action == 'update' else next_id
            result[section].append(dict(id=item_id, text=body,
                                        windows=sorted(set(prior_windows) | {window_id})))
            entry['result_id'] = item_id
            if action == 'add':
                next_id += 1
    duplicates = []
    for section, items in result.items():
        seen = {}
        for item in sorted(items, key=lambda item: item['id']):
            text = item['text']
            if text in seen:
                survivor = seen[text]
                survivor['windows'] = sorted(set(survivor['windows']) | set(item['windows']))
                duplicates.append(dict(id=item['id'], retained_id=survivor['id']))
            else:
                seen[text] = item
        result[section] = list(seen.values())
    counts = dict(Counter(entry['action'] for entry in audit if entry['valid']))
    return result, next_id, dict(operations=audit, counts=counts, exact_duplicates=duplicates)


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
