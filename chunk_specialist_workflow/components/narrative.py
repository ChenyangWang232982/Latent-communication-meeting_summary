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


def local_reports_context(reports):
    return (
        '\nBEGIN CHRONOLOGICAL LOCAL SUMMARIES\n' +
        json.dumps(reports, ensure_ascii=False) + '\nEND CHRONOLOGICAL LOCAL SUMMARIES'
    )


def draft_request(reports):
    return (
        NARRATIVE_TASK +
        'Use the local summaries below as the evidence for this draft. Where they disagree, '
        'preserve uncertainty unless they establish a revision. Reports follow primary-window '
        'order, and their supplementary evidence may come from other times. ' +
        NARRATIVE_OUTPUT + local_reports_context(reports)
    )


def review_request(draft):
    return (
        'Review the draft against the selected meeting transcript. Check one topic at a time '
        'for material omissions, incorrect decision states, and conditions attached to the '
        'wrong option. Look for consequential decisions even if the draft omits the entire topic. '
        'Use the latest explicit evidence for each option and scope. Check which specific '
        'options were ruled out, and distinguish trials or cost estimates from actual changes. '
        'Keep unresolved matters pending and apply each condition only where the evidence supports it. '
        'Avoid assuming a decision from missing evidence. Preserve the supported parts of the '
        'draft and revise only where the selected source warrants a change. '
        'First list material additions and corrections briefly with their evidence, or write '
        'None if there are no changes. Then write the exact delimiter FINAL_NARRATIVE on its own '
        'line and follow it with the complete revised summary in natural-language prose. '
        'Use the source language. '
        '\nBEGIN UNVERIFIED DRAFT\n' + draft + '\nEND UNVERIFIED DRAFT'
    )


def decision_table_request(reports):
    return (
        'Use the selected source to resolve the meeting’s consequential choices. Use local summaries '
        'as unverified pointers. Before writing any rows, group mentions by decision topic and scope '
        'across all windows. Merge aliases, recaps and repeated mentions. Keep one row per distinct '
        'option and scope. List competing options in the same row when a single choice resolves them '
        'and their statuses can be stated clearly. Give separately excluded features their own rows. '
        'Use separate rows for different product versions or scopes only when their outcomes differ. '
        'For each row, check later source evidence for explicit acceptance, retention, rejection or '
        'deferral. An earlier proposal, cost estimate or feasibility discussion cannot override an '
        'explicit decision. If the source supports only further investigation, mark the choice as '
        'pending, even if the team welcomed the idea. Apply a condition only to the option and '
        'scope the evidence supports. Use unclear when available evidence cannot resolve the status. '
        'Supplementary blocks can come from other times, so resolve changes by source order. '
        'Return only a compact Markdown table in the source language with up to 12 rows, prioritizing '
        'explicit outcomes and consequential unresolved choices. Skip incidental details and '
        'evaluation ratings unless they directly determine a decision. Use four columns: topic, option '
        'and scope; final supported status; applicable condition; and decisive source evidence. '
        'For each row, briefly state what was said that supports the status, with a source block '
        'or window ID if identifiable. A window ID alone is insufficient. Use supplied IDs only.' +
        local_reports_context(reports)
    )


def summary_request(reports, evidence=None, *, decision_status_guidance=False, decision_table=None):
    request = (
        NARRATIVE_TASK +
        'The selected source context is authoritative; the local summaries below are unverified notes. '
        'They are ordered by primary window. Supplementary blocks may come from earlier or later '
        'points, so use actual source order to resolve revisions. ' + NARRATIVE_OUTPUT +
        local_reports_context(reports)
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
    if decision_table is not None:
        request += (
            '\nUse this draft decision table to check coverage. Verify its rows against the selected '
            'source and preserve each supported material status in the prose. Correct or omit rows '
            'the source does not support. Cover other important meeting content using the local '
            'summaries and source. Return the narrative only. '
            '\nBEGIN DRAFT DECISION TABLE\n' + decision_table + '\nEND DRAFT DECISION TABLE'
        )
    return request
