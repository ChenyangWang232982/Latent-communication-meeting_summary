"""Aggregate explicit AI-assisted target annotations; no generation or keyword scoring."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

CONDITIONS = ('baseline', 'semantic', 'direct_text')
SUITES = ('same_name', 'alias_name')


def wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [center-half, center+half]


def paired(a, b):
    """a minus b, with record-level paired percentile bootstrap and exact McNemar."""
    differences = [int(x)-int(y) for x, y in zip(a, b)]
    wins, losses = differences.count(1), differences.count(-1)
    discordant = wins + losses
    p = min(1.0, 2 * sum(math.comb(discordant, k)
                        for k in range(min(wins, losses)+1)) / 2**discordant)
    rng = random.Random(7)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    return dict(n=len(a), difference=mean(differences), wins=wins, losses=losses,
                ties=len(a)-discordant, bootstrap_95=[draws[249], draws[9749]],
                exact_mcnemar_p=p)


def aggregate(run_dir, review_dir, output_dir):
    run_dir, review_dir, output_dir = map(Path, (run_dir, review_dir, output_dir))
    audit = json.loads((review_dir.parent/'summary.json').read_text(encoding='utf-8'))
    rows = []
    for path in sorted(review_dir.glob('*.json')):
        rows.extend(json.loads(path.read_text(encoding='utf-8')))
    expected = {(suite, sid, c) for suite in SUITES
                for sid in audit['suites'][suite]['sample_ids'] for c in CONDITIONS}
    keys = [(r['suite'], r['id'], r['condition']) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError('Annotations must cover each saved final answer exactly once')
    for r in rows:
        path = Path(r['output_path'])
        relative = path.resolve().relative_to(run_dir.resolve())
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        fingerprints = {key.replace('\\', '/'): value for key, value in
                        audit['suites'][r['suite']]['fingerprints'].items()}
        if digest != fingerprints[relative.as_posix()]:
            raise ValueError(f'Saved answer changed: {relative}')
        r['output_sha256'], r['output_relative_path'] = digest, relative.as_posix()
        normalized = ' '.join(raw.decode('utf-8').split())
        for quote in r['evidence_quotes']:
            if ' '.join(quote.split()) not in normalized:
                raise ValueError(f'Quote is not verbatim: {r["suite"]}/{r["index"]}/{r["condition"]}: {quote}')
        facts = r['fact_correct']
        if len(facts) != 2 or any(type(v) is not bool for v in facts):
            raise ValueError('Each row needs two explicit Boolean fact judgments')
        complete = all(facts) and r['identity_clear'] and not r['target_contradiction']
        if r['complete_correct'] != complete or (r['status'] == 'correct') != complete:
            raise ValueError(f'Inconsistent derived correctness: {r["suite"]}/{r["index"]}/{r["condition"]}')
    rows.sort(key=lambda r: (SUITES.index(r['suite']), r['index'], CONDITIONS.index(r['condition'])))
    result = dict(assessment='AI-assisted target-specific annotation; not human evaluation',
                  run=str(run_dir.resolve()), answer_count=len(rows),
                  bootstrap_repetitions=10000, seed=7, groups={}, comparisons={})
    groups = {}
    for suite in SUITES:
        result['groups'][suite] = {}
        for c in CONDITIONS:
            group = [r for r in rows if r['suite'] == suite and r['condition'] == c]
            groups[suite, c] = group
            hits = sum(r['complete_correct'] for r in group)
            result['groups'][suite][c] = dict(n=len(group), correct=hits,
                complete_accuracy=hits/len(group), wilson_95=wilson(hits, len(group)),
                retained_attributes=sum(sum(r['fact_correct']) for r in group),
                attribute_denominator=2*len(group),
                attribute_retention=sum(sum(r['fact_correct']) for r in group)/(2*len(group)),
                statuses=dict(Counter(r['status'] for r in group)),
                ambiguous_cases=sum(r.get('ambiguous', False) for r in group),
                complete_ambiguous_cases=sum(r.get('complete_ambiguous',False) for r in group),
                ambiguity_sensitivity_bounds=[
                    sum(r['complete_correct'] and not r.get('complete_ambiguous',False) for r in group)/len(group),
                    sum(r['complete_correct'] or r.get('complete_ambiguous',False) for r in group)/len(group)],
                contradictions=sum(r['target_contradiction'] for r in group))
        for a, b in (('semantic','baseline'), ('semantic','direct_text'), ('baseline','direct_text')):
            result['comparisons'][f'{suite}:{a}-{b}'] = paired(
                [r['complete_correct'] for r in groups[suite,a]],
                [r['complete_correct'] for r in groups[suite,b]])
    for c in CONDITIONS:
        result['comparisons'][f'alias_minus_same:{c}'] = paired(
            [r['complete_correct'] for r in groups['alias_name',c]],
            [r['complete_correct'] for r in groups['same_name',c]])
    # One exploratory family: six within-suite and three paired naming comparisons.
    ordered = sorted(result['comparisons'].values(), key=lambda r:r['exact_mcnemar_p'])
    adjusted = 0.0
    for i, comparison in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(ordered)-i)*comparison['exact_mcnemar_p']))
        comparison['holm_p_9_comparisons'] = adjusted
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'accuracy_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output_dir/'annotations.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (output_dir/'case_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields = ['suite','index','id','condition','attribute_a_correct','attribute_b_correct',
                  'identity_clear','target_contradiction','complete_correct','status','ambiguous','complete_ambiguous',
                  'reason_zh','evidence_quotes','output_relative_path','output_sha256']
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in rows:
            d={k:r.get(k,'') for k in fields}
            d.update(attribute_a_correct=r['fact_correct'][0],attribute_b_correct=r['fact_correct'][1],
                     evidence_quotes=json.dumps(r['evidence_quotes'],ensure_ascii=False))
            writer.writerow(d)
    lines=['# 实验4：目标属性聚合正确率（AI辅助核对）','',
        '范围：两组各20个目标、三种方法，共120份保存摘要；两组共享20场原会议。',
        '不重新推理、不调用外部评分服务；标注由助手逐份阅读后给出，程序只核验与汇总。',
        '这不是盲评或人工独立评价，也不是整份会议摘要的总体事实准确率。','',
        '主指标：两个互补属性均准确归于同一目标对象，且全篇不存在相关否定、替换或虚构冲突，记1，否则0。',
        '辅助指标：正确且未被后文推翻的目标属性数/40；这是固定事实的正确保留率（召回口径），不是Precision。',
        '两属性不必同句、同章节；明确等价称谓或无歧义指代可以合并，单凭金标准不能替输出补上别名关系。',
        '一般性的“后来补充”不自动判错；明确称互补属性互斥、纠正、替换或无法解决则判错。','',
        '| 挑战组 | 方法 | 完整聚合正确 | 正确率 | Wilson 95%区间 | 正确属性/40 | 属性保留率 | 目标矛盾案例 |',
        '|---|---|---:|---:|---|---:|---:|---:|']
    for suite in SUITES:
        for c,g in result['groups'][suite].items():
            lo,hi=g['wilson_95']
            lines.append(f'| {suite} | {c} | {g["correct"]}/{g["n"]} | {g["complete_accuracy"]:.1%} | [{lo:.1%}, {hi:.1%}] | {g["retained_attributes"]}/40 | {g["attribute_retention"]:.1%} | {g["contradictions"]} |')
    lines += ['', '## 歧义判定敏感性','',
        '只纳入可能改变完整聚合判定的措辞歧义；已有其他明确遗漏或矛盾的案例不因单项歧义改成完整成功。',
        '下界将这些案例视为失败，上界视为成功；这是评分敏感性范围，不是置信区间。',
        '| 组 | 方法 | 影响完整判定的歧义案例 | 完整正确率敏感性范围 |',
        '|---|---|---:|---|']
    for suite in SUITES:
        for c,g in result['groups'][suite].items():
            lo,hi=g['ambiguity_sensitivity_bounds']
            lines.append(f'| {suite} | {c} | {g["complete_ambiguous_cases"]} | {lo:.1%}–{hi:.1%} |')
    lines += ['', '## 配对差异','',
        '| 比较（前者减后者） | 正确率差（百分点） | 改善/退步/相同 | 配对bootstrap 95%区间（百分点） | McNemar精确p | Holm校正p |',
        '|---|---:|---|---|---:|---:|']
    for label,c in result['comparisons'].items():
        lo,hi=c['bootstrap_95']
        lines.append(f'| {label} | {100*c["difference"]:+.1f} | {c["wins"]}/{c["losses"]}/{c["ties"]} | [{100*lo:.1f}, {100*hi:.1f}] | {c["exact_mcnemar_p"]:.4f} | {c["holm_p_9_comparisons"]:.4f} |')
    lines += ['', '这些是结果已知后进行的探索性评分。bootstrap按同一原会议配对重采样10000次，seed7；',
        'McNemar使用不一致配对的精确二项检验，9个比较作为一个Holm校正族。',
        '小型人工构造集的区间只描述本集重采样不确定性，不能证明真实会议总体的准确率。',
        '需同时报告改善与退步，不因同窗命中或目标属性词出现就给正确分。','',
        '## 逐例记录','',
        '详见同目录case_scores.csv与annotations.json，含逐例理由、原文引句、文件路径及SHA-256。',
        '源标注保留于accuracy_review/；程序验证120条唯一覆盖、输出hash、引句确实出现以及评分逻辑一致。',
        '语义判断仍可能出错；无独立人工复核时，应保持“AI辅助核对”的报告标签。']
    (output_dir/'accuracy_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:22]))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--review-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    aggregate(args.run_dir,args.review_dir,args.output_dir)
