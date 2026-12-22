"""Optional additive specialist attention priors in source block order."""
import math


def evidence_bias(window, blocks, protected, source_length, mode, recency):
    local = set(window['positions'])
    protected = set(protected)
    positions = range(source_length) if mode == 'full' else window['positions']
    # Limit the combined prior of background rows to 1/4 of local transcript
    # rows for equal logits. Actual attention still depends on Q and K.
    outside = source_length - len(local)
    background = math.log(min(1., max(1, len(local - protected)) / (4 * max(1, outside))))
    boosts = {}
    for pair in window['matches']:
        first, last = sorted((pair['anchor_block_id'], pair['block_id']))
        for i in (first, last):
            gain = math.log(2) + (math.log(recency) if i == last else 0.)
            for p in blocks[i]:
                if p in local and p not in protected:
                    boosts[p] = max(boosts.get(p, 0.), gain)
    bias = [boosts.get(p, 0.) if p in local else background for p in positions]
    return positions, bias
