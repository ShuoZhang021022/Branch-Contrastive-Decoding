"""Verify the sealed audit against original logs and export readable review records.

Read-only with respect to the original experiment and sealed annotations.
No model loading, generation, or teacher-forced model scoring.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUN = BASE.parents[1] / 'experiment_data_20261127/server_snapshot/bcd-project/experiment/code/runs/main'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))

def write(name, value):
    (BASE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

seal = read(BASE / 'annotation_seal.json')
for name, digest in seal['sha256'].items():
    assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == digest, name
events = {}
with (BASE / 'events_private.jsonl').open(encoding='utf-8') as stream:
    for line in stream:
        e = json.loads(line)
        assert e['event_id'] not in events
        events[e['event_id']] = e
assert len(events) == 22012

checked_outputs = checked_events = 0
for queue in read(RUN / 'plan.json')['queues']:
    if queue['stage'] != 'main' or queue['method'] != 'R':
        continue
    path = RUN / 'queues' / queue['id'] / 'attempt-001/outputs.jsonl'
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            checked_outputs += 1
            for trace in row['trace']:
                event_id = f"{row['dataset']}|{row['question_id']}|s{row['seed']}|e{trace['event']}"
                e = events[event_id]
                ell = trace['ell']
                assert ell == e['ell']
                scores = [ell[i][i] - max(ell[j][i] for j in range(3) if i != j) for i in range(3)]
                assert max(abs(x - y) for x, y in zip(scores, trace['scores'])) < 1e-10
                i = trace['selected']
                assert scores[i] == max(scores)
                assert i == e['selected']
                assert e['selected_score'] == scores[i]
                assert e['strongest_competitor'] == max((j for j in range(3) if j != i), key=lambda j: ell[j][i])
                for j, candidate in enumerate(e['candidates']):
                    assert candidate['root_token_id'] == trace['roots'][j]
                    assert candidate['future_token_ids'] == trace['futures'][j]
                block = [trace['roots'][i]] + trace['futures'][i]
                offset = trace['output_offset']
                assert row['output_ids'][offset:offset + len(block)] == block
                checked_events += 1
assert checked_outputs == 600 and checked_events == len(events)

# Reproduce the approved sampling, including shuffled blind identities.
protocol = read(BASE / 'protocol.json')
rng = np.random.default_rng(protocol['seed'])
slots = []
top_ids = {}
for ds in ('gsm8k', 'math500'):
    population = sorted((e for e in events.values() if e['dataset'] == ds), key=lambda e: e['event_id'])
    high = sorted(population, key=lambda e: (-e['selected_score'], e['event_id']))[:math.ceil(.1 * len(population))]
    top_ids[ds] = {e['event_id'] for e in high}
    for stratum, pool in [('top_decile', high), ('uniform_all', population)]:
        for index in rng.choice(len(pool), 25, replace=False):
            slots.append((pool[int(index)]['event_id'], stratum))
order = rng.permutation(len(slots))
key = read(BASE / 'review_key_private.json')
for number, index in enumerate(order, 1):
    k = key[number - 1]
    assert k['blind_id'] == f'B{number:03d}'
    assert (k['event_id'], k['stratum']) == slots[int(index)]

# An internal check available without rerunning the model: identical future
# token sequences should have similar own-rollout and cross-score likelihoods.
identical = []
for e in events.values():
    for i, c in enumerate(e['candidates']):
        for j, other in enumerate(e['candidates']):
            if i != j and c['future_token_ids'] == other['future_token_ids']:
                own, cross = e['ell'][j][j], e['ell'][j][i]
                identical.append(dict(event_id=e['event_id'], continuation_i=i, conditioning_j=j,
                    cross_logp=cross, own_logp=own, absolute_difference=abs(cross-own),
                    root=other['root'], future=c['future']))
differences = [x['absolute_difference'] for x in identical]
existing = read(BASE / 'equal_continuation_consistency.json')
assert len(identical) == existing['exact_equal_continuation_comparisons'] == 3902
assert np.allclose(np.percentile(differences, [0, 50, 90, 99, 100]), existing['difference_quantiles'], atol=1e-12, rtol=0)

blinded = {x['blind_id']: x for x in read(BASE / 'review_blinded.json')}
frozen = {x['blind_id']: x for x in read(BASE / 'annotations_frozen.json')}
revealed = read(BASE / 'review_revealed.json')
names = {'L': '词法/分词', 'S': '句法/表达', 'M': '数学内容/局部计算', 'D': '明确推理方向', 'U': '不确定'}
lines = ['R 分叉机制分析：100 个样本的逐条复核记录',
    '模型辅助判读；不代表独立人工标注。标注封存后才揭示组别、分数及最强竞争候选。',
    '“跨接”指相同选中后缀接到其他起点；不是其他候选自身实际采样的续写。',
    'H/M/L=判读信心；Y/N/U=可见表层不适配；S 不等于必然有语法错误。',
    '前文为该分叉前最后 100 个输出 token；其余上下文可按事件编号在原始输出中复查。', '']
for x in revealed:
    bid = x['blind_id']
    b, a = blinded[bid], frozen[bid]
    assert x['binding_annotation'] == a['rivals'][str(x['strongest_competitor'])]
    assert set(a['rivals']) == {str(j) for j in range(3) if j != b['selected']}
    e = events[x['event_id']]
    lines += ['=' * 76, f"{bid} | {x['dataset']} | {x['stratum']} | {x['event_id']}",
        f"选中候选 {x['selected']}；最强竞争候选 {x['strongest_competitor']}；log R={x['selected_score']:.9f} nats；阶段={x['phase']}",
        '题目：' + b['problem'], '前文：' + b['prefix'], '候选自身采样的短续写：']
    for c in b['candidates']:
        lines.append(f"  [{c['index']}] " + json.dumps(c['own_block'], ensure_ascii=False))
    lines.append('同一选中后缀的跨接比较：')
    for j, label in a['rivals'].items():
        c = b['candidates'][int(j)]
        lines.append(f"  [{j}] " + json.dumps(c['selected_future_after_this_root'], ensure_ascii=False)
            + f" | {names[label['label']]} | 信心{label['confidence']} | 可见不适配{label['visible_surface_incompatibility']}")
    lines += ['盲判文字依据：' + a['rationale'],
        f"主汇总标签（最强竞争候选）：{names[x['binding_annotation']['label']]}",
        f"log P(z|s,a_selected)={x['selected_diagonal_logp']:.9f}",
        f"log P(z|s,a_strongest_rival)={x['strongest_competitor_logp']:.9f}", '']
(BASE / '标注复核.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

validation = dict(
    sealed_annotation_hashes_unchanged=True,
    original_R_outputs_checked=checked_outputs,
    original_R_events_checked=checked_events,
    candidate_ids_and_cross_score_matrices_match_original=True,
    selected_argmax_and_entire_committed_blocks_match_original=True,
    sampling_reproduced_exactly=True,
    sample_slots=len(key),
    unique_sample_events=len({x['event_id'] for x in key}),
    unique_sample_questions=len({x['question_id'] for x in key}),
    rival_annotations=sum(len(x['rivals']) for x in frozen.values()),
    uniform_all_samples_also_in_top_decile={ds: sum(x['dataset'] == ds and x['stratum'] == 'uniform_all' and x['event_id'] in top_ids[ds] for x in key) for ds in top_ids},
    equal_continuation_consistency_reproduced=True,
    previous_exact_revision_decoded_text_check=read(BASE / 'tokenizer_manifest.json')['decoded_output_texts_verified'],
    new_experiment_model_forwards=0,
    original_experiment_files_modified=False,
    chart_visually_inspected=True,
    annotation_limits='One assistant, not independent human annotation; visible text categories are not causal or tokenwise likelihood attribution.',
)
write('audit_validation.json', validation)
print(json.dumps(validation, ensure_ascii=False, indent=2))
