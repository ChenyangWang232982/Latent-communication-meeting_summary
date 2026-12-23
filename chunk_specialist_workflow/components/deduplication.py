"""Find cross-section overlap candidates and apply explicit consolidation edits."""
import json
import re
from collections import Counter

from .consolidation import FINAL_TOKEN_BUDGET
from .issue_review import issue_items


SECTION_HEADINGS = {
    'context': 'Key Context',
    'decisions': 'Decisions',
    'actions': 'Action Items',
    'open_issues': 'Open Issues',
}


def collect_items(integrated):
    items = []
    for role, report in integrated.items():
        for item in issue_items(report):
            items.append(dict(id=len(items) + 1, section=role, text=item['text']))
    return items


def candidate_pairs(items, router, threshold):
    """Keep up to three nearest cross-section neighbors per item."""
    if not items:
        return [], dict(embedding_input_tokens=0)
    vectors, stats = router.encode([item['text'] for item in items])
    similarities = (vectors @ vectors.T).tolist()
    matches = {}
    for i, item in enumerate(items):
        neighbors = sorted(
            ((score, j) for j, score in enumerate(similarities[i])
             if items[j]['section'] != item['section'] and score >= threshold),
            reverse=True)
        for score, j in neighbors[:3]:
            ids = tuple(sorted((item['id'], items[j]['id'])))
            matches[ids] = round(score, 4)
    pairs = [dict(ids=list(ids), cosine=score) for ids, score in
             sorted(matches.items(), key=lambda entry: (-entry[1], entry[0]))]
    return pairs, stats


def edit_request(items, pairs):
    data = dict(items=items, similar_pairs=pairs)
    return (
        'Edit the numbered meeting notes into a concise, consistent meeting summary. '
        'The selected source is authoritative. The similarity pairs only suggest related claims; '
        'check the evidence and meaning of each item. Related decisions, future tasks and unresolved '
        'implementation conditions may coexist when each adds distinct information. '
        'Keep context for objectives, essential background and constraints; decisions for supported outcomes '
        'and provisional status; actions for explicit future commitments and owners; open_issues for '
        'genuinely unresolved matters. Resolve revisions against the actual source order. '
        'Remove redundant and unsupported assertions. Preserve distinct details, owners, conditions, '
        'dates, quantities and negations. Prioritize material outcomes over incidental options. '
        f'Aim for about {FINAL_TOKEN_BUDGET} tokens in the assembled summary, with concise bullets. '
        'Return only a JSON array of necessary edits; any item not edited is kept verbatim. '
        'Use {"action":"drop","ids":[ID]} for redundant or unsupported items; '
        '{"action":"move","ids":[ID],"section":"decisions"} to change section without rewriting; '
        '{"action":"replace","ids":[ID],"section":"actions","text":"revised item"} to correct or shorten; '
        '{"action":"merge","ids":[ID1,ID2],"section":"context","text":"combined item"} to combine items. '
        'Allowed sections are context, decisions, actions, open_issues. Examples show the schema only. '
        'Use actual IDs from the input. Include each input ID in at most one edit. '
        'Use the source language for replacement text. Do not output new standalone items or a rewritten summary. '
        'If no changes are needed return [].\nBEGIN NOTES\n' + json.dumps(data, ensure_ascii=False) + '\nEND NOTES'
    )


def parse_array(answer):
    try:
        content = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', answer.strip(), flags=re.IGNORECASE)
        edits = json.loads(content)
        if not isinstance(edits, list):
            raise ValueError('Expected JSON array')
        return edits, None
    except (ValueError, TypeError) as exc:
        return [], str(exc)


def render_summary(items):
    return '\n\n'.join('## ' + heading + '\n' +
                       '\n'.join('- ' + item['text'] for item in items if item['section'] == role)
                       for role, heading in SECTION_HEADINGS.items())


def apply_edits(items, answer):
    """Apply non-overlapping valid edits; otherwise preserve the original items."""
    edits, error = parse_array(answer)
    by_id = {item['id']: item for item in items}
    validated = []
    audit = []
    for edit in edits:
        if not isinstance(edit, dict):
            audit.append(dict(edit=edit, valid=False))
            continue
        ids = edit.get('ids')
        action, section, body = edit.get('action'), edit.get('section'), edit.get('text')
        valid = (isinstance(ids, list) and bool(ids)
                 and all(type(i) is int and i in by_id for i in ids)
                 and len(set(ids)) == len(ids)
                 and action in ('drop', 'move', 'replace', 'merge')
                 and (len(ids) >= 2 if action == 'merge' else len(ids) == 1)
                 and (action == 'drop' or isinstance(section, str) and section in SECTION_HEADINGS)
                 and (action not in ('replace', 'merge') or isinstance(body, str) and bool(body.strip())))
        row = dict(edit=edit, valid=bool(valid))
        audit.append(row)
        if valid:
            validated.append(row)
    occurrences = Counter(i for row in validated for i in row['edit']['ids'])
    result = dict(by_id)
    for row in validated:
        edit = row['edit']
        ids = edit['ids']
        if any(occurrences[i] > 1 for i in ids):
            row['valid'] = False
            row['error'] = 'Overlapping edits; original items retained'
            continue
        for i in ids:
            del result[i]
        action = edit['action']
        if action != 'drop':
            first = min(ids)
            body = by_id[first]['text'] if action == 'move' else edit['text'].strip()
            result[first] = dict(id=first, section=edit['section'], text=body)
    ordered = [result[i] for i in sorted(result)]
    summary = render_summary(ordered)
    counts = dict(Counter(row['edit']['action'] for row in audit if row['valid']))
    return summary, dict(edits=audit, counts=counts, parse_error=error, raw_response=answer,
                         before_count=len(items), after_count=len(ordered), retained_items=ordered)
