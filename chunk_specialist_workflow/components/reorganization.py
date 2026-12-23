"""Reorganize disjoint groups of related meeting notes into summary sections."""
import json
import re

from .consolidation import FINAL_TOKEN_BUDGET
from .deduplication import SECTION_HEADINGS, render_summary


def topic_groups(items, pairs):
    """Connected components of the candidate graph, including singleton notes."""
    by_id = {item['id']: item for item in items}
    neighbors = {item_id: set() for item_id in by_id}
    for pair in pairs:
        a, b = pair['ids']
        neighbors[a].add(b)
        neighbors[b].add(a)
    remaining = set(by_id)
    groups = []
    for first in sorted(by_id):
        if first not in remaining:
            continue
        component, pending = [], [first]
        remaining.remove(first)
        while pending:
            item_id = pending.pop()
            component.append(item_id)
            for other in sorted(neighbors[item_id] & remaining):
                remaining.remove(other)
                pending.append(other)
        groups.append(dict(id=len(groups) + 1, items=[by_id[i] for i in sorted(component)]))
    return groups


def reorganization_request(groups):
    return (
        'Reorganize these groups of meeting notes into a coherent and concise meeting summary. '
        'Each group contains potentially related claims, not necessarily duplicate or equivalent facts. '
        'Read all groups and the selected source. Resolve actual revisions and distinguish tentative '
        'proposals from supported decisions. Consider relevant facts across groups and reorganize '
        'them into four complete sections. A related decision, assigned '
        'action and unresolved implementation dependency belong in different sections when each adds '
        'information. Preserve owners, dates, quantities, units, scope, conditions and negations. '
        'Merge redundant wording and omit unsupported or inconsequential details. '
        'Keep context for essential background and constraints; decisions for supported outcomes; '
        'actions for explicit future obligations; open_issues for unresolved matters at meeting end. '
        'Do not move a final decision into context or present it as an open issue. '
        f'Aim for about {FINAL_TOKEN_BUDGET} tokens in the final assembled notes. '
        'Return one JSON object with exactly four keys: '
        '{"context":["background"],"decisions":["decision"],"actions":["task"],'
        '"open_issues":["remaining issue"]}. Each value is an array of concise bullet text strings '
        'in the source language. Use an empty array if that section has no supported content. '
        'This object is the complete final summary; preserve every important supported detail that '
        'should appear. Include each distinct fact once, in its appropriate section. '
        'Do not return group IDs, edit instructions, or introductory text. '
        'Return JSON only.\nBEGIN GROUPS\n' + json.dumps(groups, ensure_ascii=False) + '\nEND GROUPS'
    )


def apply_reorganization(groups, answer):
    """Render the complete structured summary once, or fall back to the original notes."""
    original = [item for group in groups for item in group['items']]
    response = None
    try:
        content = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', answer.strip(), flags=re.IGNORECASE)
        response = json.loads(content)
        if not isinstance(response, dict) or set(response) != set(SECTION_HEADINGS):
            raise ValueError('Expected exactly four section arrays in a JSON object')
        for bullets in response.values():
            if not isinstance(bullets, list) or not all(isinstance(text, str) and text.strip() for text in bullets):
                raise ValueError('Section values must be arrays of non-empty strings')
        if original and not any(response.values()):
            raise ValueError('Empty summary for non-empty notes')
        selected = [dict(section=role, text=text.strip())
                    for role in SECTION_HEADINGS for text in response[role]]
        error = None
    except (ValueError, TypeError) as exc:
        selected = sorted(original, key=lambda item: item['id'])
        error = str(exc)
    # Remove identical text within a section without making semantic judgments.
    ordered, seen = [], set()
    for item in selected:
        key = (item['section'], item['text'].strip())
        if key not in seen:
            ordered.append(item)
            seen.add(key)
    return render_summary(ordered), dict(parse_error=error, raw_response=answer,
        edits=[dict(response=response, valid=error is None)], before_count=len(original),
        after_count=len(ordered), counts=dict(groups=len(groups), fallback=error is not None,
            exact_duplicates_removed=len(selected)-len(ordered)),
        retained_items=ordered)
