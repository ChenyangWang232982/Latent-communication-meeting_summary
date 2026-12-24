"""Chronological prose prompts for the narrative summary experiment."""
from .final_evidence import evidence_line


KNOWLEDGE_REQUEST = (
    'Read the complete meeting to create a compact contextual reference for agents that will '
    'later read individual windows. Identify the main meeting objective, participants and roles, '
    'core objects and their aliases, important attributes and alternative values, constraints, '
    'dependencies and relationships between choices that recur across the meeting. '
    'Identify competing alternatives for the same object and attribute when supported by the source, '
    'and distinguish them from compatible features or alternatives for different variants. '
    'Where essential for understanding a topic, briefly note explicit early-to-late changes in '
    'the selected option and whether the outcome is provisional or confirmed. '
    'This is a contextual reference, not the final meeting summary. Omit incidental discussion and '
    'unsupported assumptions. Use concise notes in the source language, aiming for about 300 tokens.'
)

MAX_DECISION_QUESTIONS = 8
DECISION_QUESTION_REQUEST = (
    'Read the entire meeting and write questions that help a summarizer verify what the team '
    'actually decided. Look for confirmations and recaps throughout the meeting, including at the end. '
    'Rank questions in this order: first, consequential explicit approvals, commitments and '
    'exclusions; second, earlier choices that may have been revised, narrowed or retained; '
    'third, material issues explicitly left open or deferred. Give each named feature in an '
    'explicitly approved or excluded group a place in the question, even when it was mentioned '
    'only briefly. A question may name several features that were addressed together. '
    'Use one question per distinct decision. Combine repeated discussion of the same decision '
    'across the meeting, including its scope, conditions or product variants when relevant. '
    'Name the object, property and alternatives mentioned in the source. When options may coexist '
    'or apply to different configurations, ask which configuration or condition each applies to. '
    'Ask what the team confirmed and whether a proposal or cost estimate actually changed the '
    'previous choice. Frame each question so it can be answered from the transcript. Avoid asking '
    'what the team should do or speculating about future feasibility. '
    'Use neutral wording that leaves the outcome open. Do not supply answers or assume that '
    'a choice or change occurred. Use the source language and keep the meeting’s terms. '
    f'Return at most {MAX_DECISION_QUESTIONS} short questions in priority order, one per line, '
    'each ending in a question mark. Omit headings and explanations.'
)


def knowledge_context(knowledge, *, local=True):
    return (
        '\nThe following shared orientation notes were produced from the complete meeting. '
        'Use them to interpret entities, alternatives, references and relationships. Treat them as '
        'unverified context; the source evidence determines what was actually said and decided. ' +
        ('For a local summary, keep the focus on the primary window and distinguish information '
         'coming from other times in the meeting.' if local else
         'Use the local summaries to recover important details beyond this contextual reference.') +
        '\nBEGIN SHARED CONTEXT\n' +
        knowledge + '\nEND SHARED CONTEXT'
    )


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


def render_local_reports(reports):
    return '\n\n'.join(f'Window {report["window"] + 1}\n{report["report"]}' for report in reports)


def summary_request(reports, evidence=None, knowledge=None, *, check_decisions=False, questions=()):
    request = (
        NARRATIVE_TASK +
        'The selected source context is authoritative; the local summaries below are unverified notes. '
        'They are ordered by primary window. Supplementary blocks may come from earlier or later '
        'points, so use actual source order to resolve revisions. ' + NARRATIVE_OUTPUT +
        (knowledge_context(knowledge, local=False) if knowledge is not None else '') + '\n'
        'BEGIN CHRONOLOGICAL LOCAL SUMMARIES\n' +
        render_local_reports(reports) + '\nEND CHRONOLOGICAL LOCAL SUMMARIES'
    )
    if questions:
        request += (
            '\nThe following questions flag decisions and relationships to verify. Use them to '
            'locate relevant evidence in the selected source and local summaries. Do not infer '
            'an answer from the wording or include a standalone question-and-answer section. '
            'Retain supported outcomes and unresolved alternatives in the narrative where material. '
            '\nBEGIN DECISION QUESTIONS\n' + '\n'.join(questions) + '\nEND DECISION QUESTIONS'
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
    if knowledge is not None or check_decisions:
        request += (
            '\nBefore writing, silently check coverage of the major discussion topics and '
            'participants’ substantive contributions across the entire meeting. Retain the salient '
            'agreed or provisional choices, reasons, distinct features, explicit next steps and '
            'responsible people in their natural chronological progression. Do not reduce the '
            'meeting to a list of background concepts from the shared reference. Use the actual '
            'source terminology for important objects, features and decisions when appropriate. '
            'Avoid generic concluding sentences in place of concrete outcomes. Aim for roughly '
            '300–400 tokens of natural-language prose for a typical meeting, adding detail when '
            'needed to cover important supported information. Return the summary only.'
        )
    if check_decisions:
        request += (
            '\nBefore writing, silently verify the status of each consequential choice against '
            'the selected source. Distinguish what was adopted, explicitly ruled out, left '
            'provisional, or deferred. Retain material exclusions by name when summarizing grouped '
            'decisions. A cost calculation, proposal or later mention alone does not change an '
            'existing decision. If the notes disagree, use explicit evidence of agreement or '
            'revision in source order. Keep uncertain outcomes qualified and never describe '
            'the same choice as both agreed and unresolved. Return prose only.'
        )
    return request
