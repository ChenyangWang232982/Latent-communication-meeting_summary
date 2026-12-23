"""Review candidate open issues and apply model decisions by stable item ID."""
import json
import re
from collections import Counter

from .consolidation import section


def issue_items(text):
    """Split top-level bullets, keeping nested details with their parent."""
    bullet = re.compile(r'^(\s*)(?:[-*•]|\d+[.)])\s+')
    lines = text.splitlines()
    indentation = min((len(match[1]) for line in lines if (match := bullet.match(line))), default=0)
    items = []
    current = []
    for line in lines:
        title = line.strip(' #*:_\t').lower().removesuffix(' section')
        if section(title):
            continue
        match = bullet.match(line)
        if match and len(match[1]) == indentation:
            if current:
                items.append('\n'.join(current).strip())
            current = [line[match.end():]]
        elif line.strip():
            current.append(line)
    if current:
        items.append('\n'.join(current).strip())
    return [{'id': i + 1, 'text': item} for i, item in enumerate(items)]


def review_request(items, decisions, actions):
    data = dict(decisions=decisions, actions=actions, open_issues=items)
    return (
        'Review only the numbered candidate open issues against the selected meeting source. '
        'The decisions and actions below are unverified notes. Judge what remains unresolved at the '
        'end of the meeting from actual source evidence, including explicit revisions. '
        'Use keep for a distinct, supported unresolved issue; drop for an issue already resolved, '
        'unsupported, or fully duplicated by another retained issue; replace for a partially resolved '
        'issue or a merged issue. When replacing, preserve only supported unresolved details, '
        'including specific conditions, quantities and dependencies. For duplicates, keep or replace '
        'one candidate and drop the other. A decision and its genuinely unresolved implementation '
        'dependency can coexist. An assigned task alone does not establish that its outcome is settled. '
        'If evidence is insufficient to determine whether an issue has been resolved, retain the '
        'supported uncertainty. Do not invent new issues. '
        'Return a JSON array with one object per candidate. Each object has integer id, '
        'action ("keep", "drop", or "replace"), a brief reason grounded in the source, '
        'and text only when action is replace. Use the source language for replacement text. '
        'Return JSON only.\nBEGIN NOTES\n' + json.dumps(data, ensure_ascii=False) + '\nEND NOTES'
    )


def apply_review(items, answer):
    """Preserve candidates if their structured verdict is missing or invalid."""
    try:
        content = re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$', '', answer.strip(), flags=re.IGNORECASE)
        verdicts = json.loads(content)
        if not isinstance(verdicts, list):
            raise ValueError('Expected JSON array')
        error = None
    except (ValueError, TypeError) as exc:
        verdicts, error = [], str(exc)
    by_id = {}
    seen = Counter()
    valid_ids = {item['id'] for item in items}
    for verdict in verdicts:
        if not isinstance(verdict, dict) or type(verdict.get('id')) is not int:
            continue
        issue_id = verdict['id']
        if issue_id in valid_ids:
            seen[issue_id] += 1
            by_id[issue_id] = verdict
    kept, audit = [], []
    for item in items:
        issue_id = item['id']
        verdict = by_id.get(issue_id, {})
        action = verdict.get('action')
        replacement = verdict.get('text')
        valid = (seen[issue_id] == 1 and action in ('keep', 'drop', 'replace')
                 and (action != 'replace' or isinstance(replacement, str) and bool(replacement.strip())))
        if not valid:
            action = 'keep'
        if action != 'drop':
            kept.append(replacement.strip() if action == 'replace' else item['text'])
        audit.append(dict(id=issue_id, original=item['text'], action=action,
                          reason=verdict.get('reason') if valid else 'Missing or invalid verdict; retained',
                          replacement=replacement.strip() if action == 'replace' else None,
                          valid=valid))
    result = '\n'.join('- ' + item for item in kept)
    return result, dict(verdicts=audit, parse_error=error, raw_response=answer,
                        counts=dict(Counter(row['action'] for row in audit)))
