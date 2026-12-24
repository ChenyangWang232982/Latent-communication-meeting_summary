"""Load saved source blocks and primary windows for a random control."""
import json

from .retrieval import primary_windows


def saved_evidence(case):
    selection = json.loads((case / 'selection.json').read_text(encoding='utf-8'))
    audit = selection['routing_audit']
    units = audit['sentence_coverage']
    # Existing audit contains each speaker unit's exact source-token ranges and text.
    blocks = [None] * len(units)
    texts = {}
    for unit in units:
        block_id = unit['unit']
        blocks[block_id] = [p for part in unit['source'] for p in range(*part['token_range'])]
        texts[block_id] = ''.join(part['text'] for part in unit['source'])
    original = json.loads((case / 'baseline.specialists.json').read_text(encoding='utf-8'))['windows']
    windows = primary_windows([dict(block_ids=w['primary_block_ids'] if 'primary_block_ids' in w else w['block_ids'],
                                   positions=w['positions']) for w in original])
    return blocks, texts, windows, selection
