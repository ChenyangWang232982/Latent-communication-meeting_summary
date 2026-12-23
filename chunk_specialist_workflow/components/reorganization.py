"""Reorganize disjoint groups of related meeting notes into summary sections."""
import json
from collections import Counter

from .consolidation import FINAL_TOKEN_BUDGET
from .deduplication import SECTION_HEADINGS, parse_array, render_summary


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
        'proposals from supported decisions. For each changed group, return the complete set of '
        'distinct supported facts that should survive from that group. A related decision, assigned '
        'action and unresolved implementation dependency belong in different sections when each adds '
        'information. Preserve owners, dates, quantities, units, scope, conditions and negations. '
        'Merge redundant wording and omit unsupported or inconsequential details. '
        'Keep context for essential background and constraints; decisions for supported outcomes; '
        'actions for explicit future obligations; open_issues for unresolved matters at meeting end. '
        'Do not move a final decision into context or present it as an open issue. '
        f'Aim for about {FINAL_TOKEN_BUDGET} tokens in the final assembled notes. '
        'Return a JSON array with at most one object per changed group, using its group id. '
        'Use {"id":1,"items":[{"section":"decisions","text":"decision text"},'
        '{"section":"open_issues","text":"remaining issue"}]} as the output structure. '
        'Each output item is one concise bullet in the source language. Allowed sections are context, '
        'decisions, actions, open_issues. The items list replaces every original note in that group. '
        'An empty list removes the group only if it contains no necessary supported information. '
        'Omit a group from the response if its original notes should be kept unchanged. '
        'Return JSON only.\nBEGIN GROUPS\n' + json.dumps(groups, ensure_ascii=False) + '\nEND GROUPS'
    )


def apply_reorganization(groups, answer):
    """One replacement per group; retain unchanged or invalid groups verbatim."""
    rows, error = parse_array(answer)
    by_id = {group['id']: group for group in groups}
    counts = Counter(row['id'] for row in rows
                     if isinstance(row, dict) and type(row.get('id')) is int)
    replacements = {}
    audit = []
    for row in rows:
        valid = isinstance(row, dict) and type(row.get('id')) is int
        if valid:
            group_id, items = row['id'], row.get('items')
            valid = (group_id in by_id and counts[group_id] == 1 and isinstance(items, list)
                     and all(isinstance(item, dict) and isinstance(item.get('section'), str)
                             and item['section'] in SECTION_HEADINGS and isinstance(item.get('text'), str)
                             and bool(item['text'].strip()) for item in items))
        audit.append(dict(response=row, valid=bool(valid)))
        if valid:
            replacements[group_id] = [dict(section=item['section'], text=item['text'].strip()) for item in items]
    ordered = []
    for group in groups:
        ordered.extend(replacements.get(group['id'], group['items']))
    return render_summary(ordered), dict(parse_error=error, raw_response=answer, edits=audit,
        before_count=sum(len(group['items']) for group in groups), after_count=len(ordered),
        counts=dict(groups=len(groups), reorganized=len(replacements), unchanged=len(groups)-len(replacements)),
        retained_items=ordered)
