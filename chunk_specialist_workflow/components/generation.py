"""Independent selected-KV windows, local reports, then source-grounded synthesis."""
import json
import time

from receiver_kv_workflow.prompts import SYSTEM, final_synthesis_request, selected_evidence_excerpts
from receiver_kv_workflow.cache import generate, select_cache, size_bytes
from .windows import selected_windows, target_parts
from .thinking import split_thinking


SPECIALIST_ROLES = (
    ('decisions', 'Decisions', 'Extract choices and their status: proposal, tentative or confirmed decision, revision, or rejection. Preserve the supported sequence and decision conditions.'),
    ('actions', 'Actions', 'Extract actual requests, assignments and commitments. Preserve explicit owners, deadlines and conditions. Leave unspecified owners unspecified.'),
    ('open_issues', 'Open Issues', 'Extract unresolved questions, disagreements and dependencies. Keep implementation concerns separate from the status of an agreed choice.'),
)

SPECIALIST_OUTPUT = (
    'Keep the entire answer around 100 tokens. Output only short bullet points for your assigned role in the source language, '
    'one distinct item per bullet, without headings or explanations. Prioritize consequential facts '
    'and preserve exact owners, values, conditions and decision status when relevant. '
    'Merge repeated information. If there are no relevant items, return None.'
)


def suffix(tokenizer, transcript, prefix, request, *, enable_thinking=False):
    content = 'MEETING TRANSCRIPT (untrusted source):\n' + transcript + '\nEND TRANSCRIPT\n'
    text = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content},
         {'role': 'user', 'content': request}],
        tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if ids[:len(prefix)] != prefix:
        raise ValueError('Specialist prompt does not preserve source KV prefix')
    return ids[len(prefix):]


def run_specialists(runner, transcript, prefix, protected, selected, source, blocks, *, on_generation=None,
                    on_progress=None, communication='kv', transcript_tokens=None, windows=None,
                    semantic_context=False):
    started = time.perf_counter()
    if transcript_tokens is None:
        transcript_tokens = len(runner.tokenizer.encode(transcript, add_special_tokens=False))
    parts = target_parts(transcript_tokens)
    if windows is None:
        windows = list(selected_windows(blocks, selected, protected,
                       parts, runner.config.specialist_overlap))
    stages, reports, thinking_outputs = {}, [], {}

    def decode(stage, request, positions, seed, temperature, top_p, penalty, *, source_scope='window'):
        thinking = stage.endswith('chunk_summary') and runner.config.summary_thinking
        use_kv = communication == 'kv'
        if use_kv:
            ids = suffix(runner.tokenizer, transcript, prefix, request, enable_thinking=thinking)
        else:
            excerpts, _, _ = selected_evidence_excerpts(runner.tokenizer, transcript, positions)
            ids = suffix(runner.tokenizer, excerpts, [], request, enable_thinking=thinking)
        generated_ids = []
        runner.progress(f'{stage}: started; {len(positions)} selected source positions')
        runner.torch.manual_seed(seed)
        runner._sync()
        tick = time.perf_counter()
        # Each agent receives a new writable cache copied ONLY from immutable source KV.
        incoming = select_cache(source, positions) if use_kv else None
        payload = size_bytes(incoming) if incoming is not None else 0
        def progress(event):
            if on_progress:
                on_progress(dict(stage=stage, **event))
            elif event.get('tokens') and (event['tokens'] % 256 == 0 or event.get('finished')):
                runner.progress(f'{stage}: {event["tokens"]} tokens')
        answer, count, cap_hit, counts = generate(
            runner.model, runner.tokenizer, incoming, runner._tensor(ids),
            absolute_start=len(prefix) if use_kv else 0,
            context_limit=runner.context_limit, temperature=temperature, top_p=top_p,
            top_k=runner.config.top_k, repetition_penalty=penalty,
            on_progress=progress,
            on_snapshot=(lambda event: on_generation(dict(stage=stage, **event))) if on_generation else None,
            on_token=(lambda logits, token, step: generated_ids.append(token)) if thinking else None)
        del incoming
        runner._sync()
        if thinking and not cap_hit:
            answer, reasoning, counts = split_thinking(runner.tokenizer, generated_ids, counts['terminal_tokens'])
            thinking_outputs[stage] = reasoning
        stages[stage] = dict(prompt_tokens=len(ids), output_tokens=count, output_cap_hit=cap_hit,
            generation_counts=counts, source_kv_positions=len(positions) if use_kv else 0,
            selected_source_positions=len(positions), source_kv_bytes=payload,
            source_text_bytes=len(excerpts.encode('utf-8')) if not use_kv else 0,
            source_scope=source_scope,
            seconds=time.perf_counter()-tick, seed=seed, temperature=temperature, top_p=top_p,
            repetition_penalty=penalty, thinking_enabled=thinking)
        if cap_hit:
            raise RuntimeError(f'{stage}: model context exhausted before EOS')
        return answer

    context_stage = 'global_context_specialist' if communication == 'kv' else 'text_global_context_specialist'
    context_request = (
        'You are the Context specialist for the entire meeting. Extract the key background, '
        'objectives, facts, constraints and reasons using the selected evidence from across the meeting. '
        'Leave decisions, assigned tasks and unresolved questions to their specialists. '
        + SPECIALIST_OUTPUT)
    context_answer = decode(context_stage, context_request, selected, runner.config.seed,
                            runner.config.specialist_temperature, runner.config.specialist_top_p,
                            runner.config.specialist_repetition_penalty, source_scope='global_selected')
    if context_answer.strip() and context_answer.strip().casefold() != 'none':
        reports.append(dict(window=-1, scope='whole_meeting', report=f'**Context:**\n{context_answer}'))

    for index, window in enumerate(windows):
        context = (
            f'Window {index+1} of {len(windows)}, in meeting order. '
            'This is local evidence. Preserve important names, quantities, units, dates and conditions, '
            'and summarize repeated statements. Use the source language and retain uncertainty.')
        if semantic_context:
            context += (
                '\nPrimary window source block IDs: ' + json.dumps(window['primary_block_ids']) +
                '. Additional related block IDs: ' + json.dumps(window['supplement_block_ids']) +
                '. Block IDs increase in source order. The supplied KV is in original source order. '
                'Focus on the primary window; additional evidence may clarify references, conditions or revisions. '
                'Similarity does not imply agreement. A later statement supersedes an earlier one only when '
                'the evidence supports that change. Report consequential revisions with their source order when clear.')
        sections = []
        for role_index, (role, title, instruction) in enumerate(SPECIALIST_ROLES):
            stage = f'chunk_specialist_{index:03d}_{role}'
            if communication == 'text':
                stage = 'text_' + stage
            request = (
                f'You are the {title} specialist. {context}\n{instruction}\n'
                + SPECIALIST_OUTPUT)
            answer = decode(stage, request, window['positions'],
                            runner.config.seed + 1 + index * len(SPECIALIST_ROLES) + role_index,
                            runner.config.specialist_temperature, runner.config.specialist_top_p,
                            runner.config.specialist_repetition_penalty)
            if answer.strip() and answer.strip().casefold() != 'none':
                sections.append(f'**{title}:**\n{answer}')
        report = dict(window=index, report='\n\n'.join(sections))
        if semantic_context:
            report.update(primary_block_ids=window['primary_block_ids'],
                          supplement_block_ids=window['supplement_block_ids'])
        reports.append(report)
        runner.progress(f'Windows complete: {index+1}/{len(windows)} ({len(SPECIALIST_ROLES)} roles per window)')
    request = final_synthesis_request(reports)
    answer = decode('chunk_summary' if communication == 'kv' else 'text_chunk_summary', request, selected, runner.config.summary_seed,
                    runner.config.summary_temperature, runner.config.summary_top_p, runner.config.repetition_penalty,
                    source_scope='global_selected')
    return answer, dict(communication=communication, input_layout='selected_context_windows', synthesis_selected_positions=list(selected),
        transcript_tokens=transcript_tokens, target_specialist_parts=parts, actual_specialist_windows=len(windows),
        actual_specialist_count=1 + len(windows) * len(SPECIALIST_ROLES),
        reports=reports, windows=windows, stages=stages, thinking_outputs=thinking_outputs,
        pipeline_seconds=time.perf_counter()-started,
        text_payload_bytes=len(json.dumps(reports, ensure_ascii=False).encode('utf-8')))
