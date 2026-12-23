"""Reformat saved V3 notes without dropping claims or inferring their status."""
import re
from itertools import groupby


def ranges(ids):
    parts = []
    for _, group in groupby(enumerate(ids), lambda pair: pair[1] - pair[0]):
        seq = [i for _, i in group]
        parts.append(str(seq[0]) if len(seq) == 1 else f'{seq[0]}-{seq[-1]}')
    return ','.join(parts) or 'none'


def notes(text):
    """Keep nested lists with their parent. Unknown formats remain intact."""
    section, current = '', []
    for line in text.splitlines():
        if not line.strip():
            continue
        title = line.strip(' #*:\t').lower()
        heading = title in {'context', 'key context', 'decisions', 'actions', 'action items', 'open issues'}
        if heading or re.match(r'^(?:[-*•]|\d+[.)])\s+', line):
            if current:
                yield section, '\n'.join(current)
                current = []
        if heading:
            section = title
        else:
            current.append(line.rstrip())
    if current:
        yield section, '\n'.join(current)


def groups(vectors, threshold):
    # Complete-link admission prevents A~B and B~C from implying A~C.
    scores = (vectors @ vectors.T).tolist()
    clusters = []
    for i, row in enumerate(scores):
        score, target = max(((min(row[j] for j in cluster), k)
                             for k, cluster in enumerate(clusters)), default=(-2, None))
        if score >= threshold:
            clusters[target].append(i)
        else:
            clusters.append([i])
    return clusters


def render(reports, router=None, threshold=0.75):
    lines = ['W = window; primary and extra block ranges are inclusive.']
    items = []
    for r in reports:
        label = f"W{r['window']}"
        lines.append(f"{label} primary={ranges(r['primary_block_ids'])} extra={ranges(r['supplement_block_ids'])}")
        if router is None:
            lines.append(r['report'])
        else:
            items.extend((label, section, point) for section, point in notes(r['report']))
    stats = dict(embedding_input_tokens=0)
    if items:
        vectors, stats = router.encode([point for _, _, point in items])
        clusters = groups(vectors, threshold)
        stats.update(notes=len(items), groups=len(clusters), threshold=threshold,
                     multi_window_groups=sum(len({items[i][0] for i in c}) > 1 for c in clusters))
        lines.append('Related notes grouped by similarity, in window order within each group. '
                     'Groups imply neither agreement nor a common final outcome.')
        for cluster in clusters:
            lines.append('')
            for i in cluster:
                label, section, point = items[i]
                lines.append(f'{label} {section}: {point}')
    return '\n'.join(lines), stats
