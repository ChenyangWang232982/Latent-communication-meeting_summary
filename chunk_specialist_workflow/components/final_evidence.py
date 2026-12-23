"""Retrieve chronological original speaker evidence for narrative synthesis."""
import re
import time

from vector.supplement import content_terms


def summary_queries(reports):
    """Split prose into factual sentences, interleaving windows for broad coverage."""
    queues = []
    for report in reports:
        seen = set()
        sentences = re.split(r'(?<=[.!?])\s+|(?<=[。！？])\s*|\n+', report['report'].strip())
        unique = []
        for sentence in sentences:
            sentence = sentence.strip()
            key = ' '.join(sentence.casefold().split())
            if sentence and key not in seen:
                unique.append(dict(window=report['window'], text=sentence))
                seen.add(key)
        queues.append(unique)
    return [queue[i] for i in range(max(map(len, queues), default=0))
            for queue in queues if i < len(queue)]


def source_spans(tokenizer, prefix, blocks, selected, max_tokens):
    """Keep contiguous selected source excerpts, with original position provenance."""
    retained = set(selected)
    spans = []
    for block_id, block in enumerate(blocks):
        positions = [p for p in block if p in retained]
        if not positions:
            continue
        speaker_match = re.match(r'^\s*([^:\n]{1,100}):',
            tokenizer.decode([prefix[p] for p in positions], skip_special_tokens=True))
        speaker = speaker_match[1].strip() if speaker_match else ''
        step = max_tokens - min(16, max_tokens // 4)
        for start in range(0, len(positions), step):
            part = positions[start:start+max_tokens]
            text = tokenizer.decode([prefix[p] for p in part], skip_special_tokens=True)
            if content_terms(text):
                spans.append(dict(block_id=block_id, start=part[0], end=part[-1]+1,
                                  speaker=speaker, text=text))
            if start + max_tokens >= len(positions):
                break
    return spans


def evidence_line(row):
    label = f'Block {row["block_id"]}'
    if 'start' in row:
        label += f' (positions {row["start"]}-{row["end"]-1})'
    if row.get('speaker'):
        label += f' ({row["speaker"]})'
    return label + ': ' + row['text']


def retrieve_evidence(tokenizer, router, prefix, blocks, selected, reports, budget=1200, top_k=2):
    """Reserve a retrieval opportunity for each primary window, then fill globally."""
    started = time.perf_counter()
    queries = summary_queries(reports)
    primary = {r['window']: set(r.get('primary_block_ids', [])) for r in reports}
    share = budget // max(1, len(primary))
    spans = source_spans(tokenizer, prefix, blocks, selected, max(1, min(96, share-16)))
    if not spans or not queries:
        return dict(evidence=[], queries=queries, embedding_input_tokens=0, text_tokens=0,
                    budget=budget, seconds=time.perf_counter()-started)
    source_vectors, source_stats = router.encode([span['text'] for span in spans])
    query_vectors, query_stats = router.encode([query['text'] for query in queries])
    similarities = (query_vectors @ source_vectors.T).tolist()
    ranked = [sorted(((i, cosine) for i, cosine in enumerate(row) if cosine > 0),
                     key=lambda item: (-item[1], item[0])) for row in similarities]
    costs = [len(tokenizer.encode(evidence_line(span), add_special_tokens=False)) for span in spans]
    chosen = {}
    used = 0

    def add(i, cosine, query, phase):
        nonlocal used
        span = spans[i]
        if i in chosen or used + costs[i] > budget:
            return False
        if any(other['block_id'] == span['block_id'] and
               min(other['end'], span['end']) > max(other['start'], span['start'])
               for other in chosen.values()):
            return False
        chosen[i] = dict(**span, cosine=round(cosine, 5), matched_window=query['window'],
                         query=query['text'], tokens=costs[i], phase=phase)
        used += costs[i]
        return True

    for window, block_ids in primary.items():
        candidates = sorted(
            ((cosine, i, q) for q, query in enumerate(queries) if query['window'] == window
             for i, cosine in ranked[q] if spans[i]['block_id'] in block_ids and costs[i] <= share),
            key=lambda row: (-row[0], row[1], row[2]))
        for cosine, i, q in candidates:
            if add(i, cosine, queries[q], 'primary_window'):
                break
    for rank in range(top_k):
        for query, matches in zip(queries, ranked):
            if rank < len(matches):
                i, cosine = matches[rank]
                add(i, cosine, query, 'global')
    return dict(evidence=[chosen[i] for i in sorted(chosen, key=lambda i: spans[i]['start'])], queries=queries,
        embedding_input_tokens=source_stats['embedding_input_tokens']+query_stats['embedding_input_tokens'],
        source_embedding_tokens=source_stats['embedding_input_tokens'],
        query_embedding_tokens=query_stats['embedding_input_tokens'], text_tokens=used, budget=budget,
        primary_windows_covered=sorted({row['matched_window'] for row in chosen.values()
                                        if row['phase'] == 'primary_window'}),
        seconds=time.perf_counter()-started)
