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


def update_request(state, batch, history, total, target_tokens=800):
    first, last = batch[0]['window'] + 1, batch[-1]['window'] + 1
    provenance = [
        dict(window=r['window'], primary=ranges(r.get('primary_block_ids', [])),
             supplementary=ranges(r.get('supplement_block_ids', [])))
        for r in history
    ]
    return (
        f'Incrementally update the meeting state using windows {first}-{last} of {total}. '
        'The supplied source KV contains the current batch of windows and their related supplementary blocks. '
        'Read the previous state and the new local reports as unverified notes. '
        'Block numbers indicate original source order. Supplementary evidence may precede or follow '
        'the primary window. Do not equate window order with the order of every source assertion. '
        '\nBEGIN WINDOW PROVENANCE\n' + json.dumps(provenance, ensure_ascii=False) +
        '\nEND WINDOW PROVENANCE\nBEGIN NEW REPORTS\n' +
        '\n\n'.join(f'Window {report["window"]}\n{report["report"]}' for report in batch) +
        '\nEND NEW REPORTS\nBEGIN PREVIOUS STATE\n' + json.dumps(state, ensure_ascii=False) +
        '\nEND PREVIOUS STATE\n'
        'Perform these two steps internally before returning the updated state.\n'
        '1. Preserve valid information. Start with the earlier state and group the new reports by topics '
        'already recorded. For an existing topic, rewrite one concise item to incorporate the new '
        'supported details and keep its unaffected facts. Add a separate item only for a genuinely new '
        'important decision, commitment, background fact or unresolved question. Preserve earlier '
        'unique outcomes, owners, quantities, deadlines, conditions and negations even when absent from '
        'the current batch. Do not copy every statement from the new reports into the state.\n'
        '2. Process outdated information. Retain the latest supported status of each topic according '
        'to source order. Replace superseded proposals, retractions and changed assignments rather than '
        'listing every historical version. Remove resolved issues and repeated assertions. Preserve '
        'distinct unresolved implementation details and genuinely tentative outcomes. An assigned task '
        'alone does not establish that its outcome is resolved. Reconcile contradictions across sections.\n'
        'Keep context for essential background and constraints, decisions for supported outcomes, '
        'actions for explicitly requested or promised future tasks, and open_issues for unresolved matters. '
        'Retain the source window IDs supporting each item in its windows field, using only window IDs '
        'that have been processed. These are provenance hints; do not invent exact source positions. '
        f'Aim for about {target_tokens} tokens of bullet text across all four sections, excluding JSON '
        'formatting and window IDs. The state should grow only when necessary for new consequential facts. '
        'Use brief context, compact topic-level decisions, explicit future tasks, and distinct unresolved '
        'questions. Combine repeated details, remove procedural chatter and incidental alternatives, '
        'and keep important information from earlier windows. '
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
