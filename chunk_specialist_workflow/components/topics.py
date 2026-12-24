"""Group local prose without generating, dropping or rewriting claims."""
import re
import time


def group_reports(router, reports, threshold):
    """Greedy complete-link assignment in window order on normalized embeddings."""
    start = time.perf_counter()
    sentences, provenance = [], []
    for report in sorted(reports, key=lambda row: row['window']):
        provenance.append({k: v for k, v in report.items() if k != 'report'})
        parts = re.split(r'(?<=[.!?])\s+|(?<=[。！？])\s*|\n+', report['report'].strip())
        for index, part in enumerate(s.strip() for s in parts if s.strip()):
            sentences.append(dict(window=report['window'], sentence=index, text=part))
    if not sentences:
        raise ValueError('No report sentences to group')
    vectors, stats = router.encode([s['text'] for s in sentences])
    similarities = (vectors @ vectors.T).tolist()
    groups = []
    for i, row in enumerate(similarities):
        # A bridging sentence must not join two otherwise unrelated topics.
        best, score = None, threshold
        for group in groups:
            similarity = min(row[j] for j in group)
            if similarity >= threshold and (best is None or similarity > score):
                best, score = group, similarity
        if best is None:
            groups.append([i])
        else:
            best.append(i)
    topics = [[sentences[i] for i in group] for group in groups]
    return dict(payload=dict(windows=provenance, topics=topics),
                method='chronological_greedy_complete_link', threshold=threshold,
                sentences=len(sentences), groups=len(groups),
                cross_window_groups=sum(len({s['window'] for s in topic}) > 1 for topic in topics),
                seconds=time.perf_counter() - start, **stats)
