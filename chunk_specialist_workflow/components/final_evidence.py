"""Retrieve chronological original speaker evidence for narrative synthesis."""
import math
import re
import time

from vector.supplement import information_weights


def summary_queries(reports):
    """Split prose into factual sentences, interleaving windows for broad coverage."""
    queues = []
    seen = set()
    for report in reports:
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


def retrieve_evidence(tokenizer, router, prefix, blocks, selected, reports, budget=1200, top_k=2):
    """Match report sentences to whole selected speaker spans within a text budget."""
    started = time.perf_counter()
    retained = set(selected)
    texts = {i: tokenizer.decode([prefix[p] for p in block if p in retained], skip_special_tokens=True)
             for i, block in enumerate(blocks) if retained.intersection(block)}
    signatures, weights = information_weights(texts)
    ids = [i for i in texts if signatures[i]]
    queries = summary_queries(reports)
    if not ids or not queries:
        return dict(evidence=[], queries=queries, embedding_input_tokens=0, text_tokens=0,
                    budget=budget, seconds=time.perf_counter()-started)
    source_vectors, source_stats = router.encode([texts[i] for i in ids])
    query_vectors, query_stats = router.encode([query['text'] for query in queries])
    similarities = (query_vectors @ source_vectors.T).tolist()
    ranked = [sorted(
        ((block_id, cosine, max(0.0, cosine)*math.sqrt(weights[block_id]))
         for block_id, cosine in zip(ids, row) if cosine > 0),
        key=lambda item: (-item[2], item[0]))[:top_k] for row in similarities]
    chosen = {}
    used = 0
    for rank in range(top_k):
        for query, matches in zip(queries, ranked):
            if rank >= len(matches):
                continue
            block_id, cosine, score = matches[rank]
            if block_id in chosen:
                continue
            text = texts[block_id]
            count = len(tokenizer.encode(f'Block {block_id}: {text}', add_special_tokens=False))
            if used + count > budget:
                continue
            chosen[block_id] = dict(block_id=block_id, text=text, cosine=round(cosine, 5),
                score=round(score, 5), matched_window=query['window'], query=query['text'], tokens=count)
            used += count
    return dict(evidence=[chosen[i] for i in sorted(chosen)], queries=queries,
        embedding_input_tokens=source_stats['embedding_input_tokens']+query_stats['embedding_input_tokens'],
        source_embedding_tokens=source_stats['embedding_input_tokens'],
        query_embedding_tokens=query_stats['embedding_input_tokens'], text_tokens=used, budget=budget,
        seconds=time.perf_counter()-started)
