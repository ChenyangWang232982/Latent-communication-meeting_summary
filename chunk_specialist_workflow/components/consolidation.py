"""Organize local notes by section and primary-window order."""
import json
import re


ROLE_INSTRUCTIONS = {
    'context': 'Integrate the meeting purpose, background, constraints and relevant topics. Keep distinct facts.',
    'decisions': 'Trace proposals, revisions and confirmations for each topic. Preserve the latest supported '
                 'decision, including its scope and whether it is provisional. Include rejected or deferred '
                 'options only if useful for understanding the outcome.',
    'actions': 'Integrate requested, assigned or promised future tasks. Track reassignment, cancellation, '
               'owners, deadlines and dependencies. Completed discussion or presentations are not assignments.',
    'open_issues': 'Determine what remains open at the end of the meeting. Remove issues resolved by later '
                   'evidence. Preserve outstanding disagreement, conditions and dependencies.',
}

ROLE_TOKEN_BUDGETS = {
    'context': 150,
    'decisions': 300,
    'actions': 220,
    'open_issues': 200,
}
FINAL_TOKEN_BUDGET = 800

HEADINGS = {
    'context': 'context', 'key context': 'context',
    'decisions': 'decisions', 'decision': 'decisions',
    'actions': 'actions', 'action items': 'actions',
    'open issues': 'open_issues', 'open issue': 'open_issues',
}


def section(line):
    # Accept plain and Markdown headings, including numbered headings.
    title = re.sub(r'^\s*(?:#{1,6}\s+)?(?:\d+[.)]\s+)?', '', line)
    return HEADINGS.get(title.strip(' #*:_\t').lower())


def organize_reports(reports):
    """Keep verbatim section bodies and window provenance; preserve unlabelled text."""
    organized = {role: [] for role in ROLE_INSTRUCTIONS}
    for report in sorted(reports, key=lambda report: report['window']):
        role = None
        lines = []

        def append():
            body = '\n'.join(lines).strip()
            if body:
                record = {key: report[key] for key in
                          ('window', 'primary_block_ids', 'supplement_block_ids') if key in report}
                record['report'] = body
                # Unlabelled text may contain any type of fact; let each role inspect it.
                for destination in (role,) if role else organized:
                    organized[destination].append(record)

        for line in report['report'].splitlines():
            heading = section(line)
            if heading:
                append()
                lines = []
                role = heading
            else:
                lines.append(line)
        append()
    return organized


def role_request(role, reports):
    return (
        f'Consolidate only the {role.replace("_", " ")} section of this meeting. '
        f'{ROLE_INSTRUCTIONS[role]} '
        'Use the selected source as evidence. The local reports are unverified notes, arranged by primary '
        'window in chronological order. Supplementary blocks may come from earlier or later in the meeting. '
        'Use the actual source order to resolve revisions. Repetition and recency alone do not prove consensus. '
        'Preserve names, quantities, units, dates, time ranges, negations, owners and conditions when supported. '
        'Merge redundant facts while keeping distinct details. Write concise integrated notes in the source '
        f'language. Limit the final answer to about {ROLE_TOKEN_BUDGETS[role]} tokens, excluding reasoning. '
        'Use a flat bullet list, one bullet per distinct item. Combine a revision and its latest status '
        'in the same bullet. Prioritize material outcomes, commitments and unresolved dependencies. '
        'Avoid subheadings, introductions, conclusions, repeated background and separate revision lists. '
        'Return only this section.\n'
        'BEGIN LOCAL NOTES\n' + json.dumps(reports, ensure_ascii=False) + '\nEND LOCAL NOTES'
    )
