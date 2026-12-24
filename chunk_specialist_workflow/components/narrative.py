"""Chronological prose prompts for the narrative summary experiment."""
import json

from .final_evidence import evidence_line


LOCAL_REQUEST = (
    'Summarize the main discussion in this window as one concise paragraph in the source language. '
    'Follow the original order of the discussion and connect related events. '
    'Prioritize explicit conclusions, interim agreements and revised choices in the source, '
    'including summaries by participants of what the group has decided so far. '
    'When alternatives concern the same object and property, identify the specific selected '
    'alternative and whether it is provisional or confirmed. Preserve an explicit choice even '
    'when its implementation, cost or feasibility is still being discussed. '
    'Do not replace a specific decision with a vague statement that options were discussed. '
    'Preserve important proposals, changes, outcomes, explicit commitments and constraints, '
    'including names, quantities and deadlines when they matter. Distinguish proposals and '
    'provisional preferences from agreed decisions. Integrate repeated information. '
    'The window may contain only part of the meeting, so do not claim a meeting-wide outcome '
    'without evidence. Return prose only, without headings, bullets, JSON or a list of categories.'
)

LOCAL_DECISION_STATUS = (
    ' For consequential choices, say in the paragraph whether each option was confirmed, ruled out, '
    'proposed, evaluated only, or left pending. Name distinct options even when the team accepts or '
    'rejects them together. Keep the scope of each status, such as a product version or condition. '
    'When the discussion compares a current choice with an alternative, distinguish a cost or '
    'feasibility estimate from an explicit change. Use only statuses supported by this window.'
)

FINAL_DECISION_STATUS = (
    '\nBefore writing, silently reconcile the status of each material option against the selected '
    'source, one option at a time. Use the latest explicitly supported decision for that option '
    'and scope. A later proposal, trial or estimate does not supersede it. Carry an earlier condition '
    'into the final outcome only when the evidence shows it still applies to that option and status. '
    'If useful, describe conditions attached only to an earlier proposal in a separate sentence '
    'about that proposal. When grouping decisions, name each material option ruled out and place '
    'each qualifier next to the specific option it modifies. Use separate sentences if the scope '
    'would otherwise be ambiguous. Keep deferred choices pending and separate them from decisions '
    'whose implementation details remain open. Check that the conclusion preserves these statuses.'
)


NARRATIVE_TASK = (
        'Write a concise, coherent narrative summary of the meeting in the source language. '
        'Trace the main discussion in chronological order, from its purpose through important '
        'developments to the latest supported outcomes and next steps. Include consequential '
        'decisions, commitments, owners, quantities, deadlines, conditions and remaining disagreements '
        'within the narrative as appropriate. Prioritize material information and combine repetition. '
        'When a later decision supersedes an earlier proposal concerning the same object and property, '
        'present the latest supported status while preserving the reasoning or conditions needed to '
        'understand the change. Similarity or later mention alone does not establish a change. '
)
NARRATIVE_OUTPUT = (
    'Preserve explicit uncertainty and avoid unsupported claims. Return only natural-language prose, '
    'without section headings, bullet lists, structured fields or a verification note.'
)
DIRECT_NARRATIVE_REQUEST = NARRATIVE_TASK + 'Use the full meeting transcript as source evidence. ' + NARRATIVE_OUTPUT


def summary_request(reports, evidence=None, *, decision_status_guidance=False):
    request = (
        NARRATIVE_TASK +
        'The selected source context is authoritative; the local summaries below are unverified notes. '
        'They are ordered by primary window. Supplementary blocks may come from earlier or later '
        'points, so use actual source order to resolve revisions. ' + NARRATIVE_OUTPUT +
        '\nBEGIN CHRONOLOGICAL LOCAL SUMMARIES\n' +
        json.dumps(reports, ensure_ascii=False) + '\nEND CHRONOLOGICAL LOCAL SUMMARIES'
    )
    if evidence is not None:
        request += (
            '\nThe following selected original speaker excerpts were retrieved for the topics in '
            'the local summaries. They are ordered by original source block number. Use them with '
            'the selected source KV to check the actual sequence of proposals, choices, revisions '
            'and confirmations. When alternatives concern the same object and property, distinguish '
            'competing options and the supported outcome. Preserve uncertainty when the evidence '
            'does not establish a final decision. Retrieved excerpts are supplementary evidence. '
            '\nBEGIN CHRONOLOGICAL SOURCE EVIDENCE\n' +
            '\n'.join(evidence_line(row) for row in evidence) +
            '\nEND CHRONOLOGICAL SOURCE EVIDENCE'
        )
    if decision_status_guidance:
        request += FINAL_DECISION_STATUS
    return request
