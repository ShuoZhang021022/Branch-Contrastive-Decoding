"""Descriptive follow-up: cost CIs, recorded decisions, and a compact figure.

Does not regrade, filter, tune, or regenerate outputs. The original report is kept.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / 'experiment_data_20261127/server_snapshot/bcd-project/experiment/code'
sys.path.insert(0, str(SOURCE))
from bcd.analysis import paired_stats

run = SOURCE / 'runs/main'
destination = BASE / 'analysis'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
plan, data = read(run/'plan.json'), read(run/'data.json')
report = read(destination/'report.json')
graded = read(destination/'graded_main_outputs.json')
correct = {(g['question_id'],g['method'],g['seed']):g['correct'] for g in graded}
references = {r['id']:r for ds in data['datasets'].values() for r in ds['test']}
lookup, latency = {}, {}
branch = defaultdict(lambda: dict(events=0, selected_rank=Counter(), positive_selected=0,
    selected_equals_J=0, selected_equals_C=0, score_formula_max_abs_error=0.,
    selected_log_ratios=[], complete_length_futures=0, all_futures=0,
    ties=0, validated_committed_blocks=0))
method_decisions = Counter()

for queue in plan['queues']:
    if queue['stage'] not in ('main','latency'):
        continue
    with (run/'queues'/queue['id']/'attempt-001/outputs.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['question_id'],row['method'],row['seed'])
            if queue['stage'] == 'latency':
                latency[key] = {k:row[k] for k in ('stats','counters','request_seconds')}
                continue
            for event in row['trace']:
                ell, lp = event['ell'], event['root_logprobs']
                if row['method']=='R':
                    scores = [ell[i][i]-max(ell[j][i] for j in range(3) if i!=j) for i in range(3)]
                elif row['method']=='J':
                    scores = [lp[i]+ell[i][i] for i in range(3)]
                elif row['method']=='C':
                    scores = [ell[i][i] for i in range(3)]
                else:
                    raise AssertionError('Baseline has a branch event')
                assert np.isfinite(scores).all()
                difference = max(abs(a-b) for a,b in zip(scores,event['scores']))
                assert difference < 1e-10
                selected = max(range(3),key=scores.__getitem__)
                assert selected == event['selected']
                block = [event['roots'][selected]]+event['futures'][selected]
                offset = event['output_offset']
                assert row['output_ids'][offset:offset+len(block)] == block
                method_decisions[row['method']] += 1
                if row['method'] == 'R':
                    b = branch[row['dataset']]
                    b['events'] += 1
                    b['selected_rank'][str(selected+1)] += 1
                    b['positive_selected'] += scores[selected] > 0
                    b['selected_equals_J'] += selected == max(range(3),key=lambda i:lp[i]+ell[i][i])
                    b['selected_equals_C'] += selected == max(range(3),key=lambda i:ell[i][i])
                    b['score_formula_max_abs_error'] = max(b['score_formula_max_abs_error'],difference)
                    b['selected_log_ratios'].append(scores[selected])
                    b['complete_length_futures'] += sum(len(z)==5 for z in event['futures'])
                    b['all_futures'] += len(event['futures'])
                    b['ties'] += sum(score==scores[selected] for score in scores)>1
                    b['validated_committed_blocks'] += 1
            lookup[key] = {k:row[k] for k in ('stats','counters','request_seconds','truncated','prompt_tokens')}

summary = dict(
    scope='Supplemental descriptive analysis; no change to grading, data, methods or preplanned statistics.',
    bootstrap='Same paired-question percentile bootstrap, 10000 draws, seed 271828; three repetitions stay together.',
    recorded_decision_validation=dict(by_method=dict(method_decisions),total=sum(method_decisions.values()),
        formulas_match=True,argmax_choices_match=True,entire_selected_blocks_committed=True),
    datasets={})

for ds, values in report['datasets'].items():
    ids = [q['id'] for q in data['datasets'][ds]['test']]
    indices = np.random.default_rng(271828).integers(0,len(ids),(10000,len(ids)))
    arrays = {}
    for m in ('G','J','C','R'):
        arrays[m] = {
            'flops': np.array([[lookup[(i,m,s)]['counters']['estimated_dense_matmul_flops'] for s in range(3)] for i in ids]),
            'positions': np.array([[lookup[(i,m,s)]['counters']['processed_positions'] for s in range(3)] for i in ids]),
            'length': np.array([[lookup[(i,m,s)]['stats']['committed_tokens'] for s in range(3)] for i in ids]),
            'accuracy': np.array([[correct[(i,m,s)] for s in range(3)] for i in ids],dtype=float),
        }
        # Per-request equal-row allocation is already recorded; confirm sum against queues.
        assert int(arrays[m]['flops'].sum()) == values[m]['model_dense_matmul_flops_estimate']
        assert int(arrays[m]['positions'].sum()) == values[m]['actual_processed_positions']
    metric_stats = {m:{k:paired_stats(arrays[m][k],arrays['G'][k],indices)
                        for k in ('flops','positions')} for m in arrays}
    b = branch[ds]
    scores = b.pop('selected_log_ratios')
    b['selected_log_ratio_quantiles'] = dict(zip(('p0','p25','p50','p75','p100'),map(float,np.percentile(scores,[0,25,50,75,100]))))
    b['selected_rank_fractions'] = {str(i):b['selected_rank'][str(i)]/b['events'] for i in (1,2,3)}
    b['positive_selected_fraction'] = b['positive_selected']/b['events']
    b['agreement_J_fraction'] = b['selected_equals_J']/b['events']
    b['agreement_C_fraction'] = b['selected_equals_C']/b['events']
    component_positions = {}
    for m in arrays:
        totals = Counter()
        for i in ids:
            for s in range(3):
                totals.update({k:v for k,v in lookup[(i,m,s)]['counters'].items()
                               if k.endswith('_positions') and k!='processed_positions'})
        assert sum(totals.values()) == values[m]['actual_processed_positions']
        component_positions[m] = dict(totals)
    difference = arrays['R']['length'].mean(axis=1)-arrays['G']['length'].mean(axis=1)
    ties = np.isclose(difference,0,rtol=0,atol=1e-10)
    changes = {}
    for m in ('J','C','R'):
        a,g = arrays[m]['accuracy'].astype(bool),arrays['G']['accuracy'].astype(bool)
        changes[m] = dict(improved_repetitions=int((a & ~g).sum()),worsened_repetitions=int((~a & g).sum()),
                          both_wrong=int((~a & ~g).sum()),both_correct=int((a & g).sum()))
    rrows = [lookup[(i,'R',s)] for i in ids for s in range(3)]
    baseline_useful = sum(r['stats']['committed_tokens']-1 for r in rrows)
    actual_decode = sum(r['counters']['processed_positions']-r['counters'].get('prefill_positions',0) for r in rrows)
    overhead = actual_decode-baseline_useful
    overhead_per_output = overhead/values['R']['committed_tokens']
    event_density = b['events']/values['R']['committed_tokens']
    # This is an accounting approximation, not a forecast of how a changed method behaves.
    breakeven = dict(observed_events_per_committed_token=event_density,
        actual_extra_positions_for_R_own_outputs=overhead,
        extra_positions_per_R_output_token=overhead_per_output,
        position_based_required_length_reduction=1-1/(1+overhead_per_output),
        assumptions='Hold observed overhead per committed token approximately fixed; same prompts; ignore final-token edge terms. Position-based, not FLOP or wall-time guarantee.')
    other_comparisons = {m:{k:paired_stats(arrays['R'][k],arrays[m][k],indices)
                            for k in ('accuracy','length','flops')} for m in ('J','C')}
    subset = data['datasets'][ds]['latency_ids']
    latency_detail = {}
    for m in arrays:
        r = [latency[(i,m,s)] for i in subset for s in range(3)]
        latency_detail[m] = dict(mean_tokens=float(np.mean([x['stats']['committed_tokens'] for x in r])),
            mean_seconds=float(np.mean([x['request_seconds'] for x in r])),
            sampled_questions=len(subset),outputs=len(r))
    summary['datasets'][ds] = dict(cost_statistics=metric_stats,branch_decisions=b,
        component_positions=component_positions,accuracy_changes_vs_G=changes,
        questions_R_shorter=int((difference<0).sum()),questions_R_longer=int((difference>0).sum()),
        questions_same_length=int(ties.sum()),length_difference_quantiles=dict(zip(
            ('p0','p25','p50','p75','p100'),map(float,np.percentile(difference,[0,25,50,75,100])))),
        position_breakeven=breakeven,exploratory_R_vs_J_C=other_comparisons,
        latency_subset_descriptive=latency_detail)

(destination/'supplemental_metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,4,figsize=(15,3.8),layout='constrained')
panels=[('Accuracy difference','pp'),('Output length change','%'),('Dense matmul FLOP estimate','%'),('Main queue time change','%')]
colors=['#2A6592','#B55B2E']
for j,(title,unit) in enumerate(panels):
    ax=axes[j]
    for i,ds in enumerate(('gsm8k','math500')):
        values=report['datasets'][ds]
        if j==0:
            metric=values['R']['accuracy'];value=100*metric['difference_vs_G'];ci=metric['difference_ci95'];lo,hi=100*ci['low'],100*ci['high']
        elif j in (1,2):
            metric=values['R']['length'] if j==1 else summary['datasets'][ds]['cost_statistics']['R']['flops']
            value=100*(metric['ratio_vs_G']-1);ci=metric['ratio_ci95'];lo,hi=100*(ci['low']-1),100*(ci['high']-1)
        else:
            value=100*(values['R']['cumulative_single_gpu_queue_seconds']/values['G']['cumulative_single_gpu_queue_seconds']-1);lo=hi=value
        ax.plot(value,1-i,'o',color=colors[i],markersize=7)
        ax.hlines(1-i,lo,hi,color=colors[i],linewidth=2)
        ax.annotate(f'{value:+.2f}{unit}',(value,1-i),xytext=(0,14),textcoords='offset points',ha='center',color=colors[i],weight='bold')
    ax.axvline(0,color='#888888',linestyle='--',linewidth=1)
    ax.set_yticks([1,0],['GSM8K','MATH-500'] if j==0 else ['',''])
    ax.set_ylim(-.45,1.6)
    ax.set_title(title)
    ax.set_xlabel('R relative to G ('+unit+')')
    ax.grid(axis='x',alpha=.18)
    ax.margins(x=.23)
fig.suptitle('R versus ordinary sampling: observed effects and 95% paired-question intervals',fontsize=14)
fig.supxlabel('100 questions per dataset, 3 repetitions. Right panel: observed sums of 3 single-GPU queues; no CI.',fontsize=9)
fig.savefig(destination/'R_vs_G_summary.png',dpi=180)
fig.savefig(destination/'R_vs_G_summary.pdf')
pdf_destination = BASE/'output/pdf'
pdf_destination.mkdir(parents=True,exist_ok=True)
with PdfPages(pdf_destination/'experiment_results_figures.pdf') as pages:
    pages.savefig(fig)
    for ds in ('gsm8k','math500'):
        metrics = report['datasets'][ds]
        effects,axs=plt.subplots(2,3,figsize=(14,8))
        effects.subplots_adjust(left=.07,right=.975,bottom=.10,top=.87,hspace=.46,wspace=.32)
        panels=[('accuracy','mean','ci95','Accuracy',100),
                ('accuracy','difference_vs_G','difference_ci95','Accuracy difference vs G (pp)',100),
                ('length','mean','ci95','Committed output tokens',1),
                ('length','ratio_vs_G','ratio_ci95','Length ratio vs G',1),
                ('isolated_latency','mean','ci95','Isolated request latency (seconds)',1),
                ('isolated_latency','difference_vs_G','difference_ci95','Latency difference vs G (seconds)',1)]
        for ax,(key,field,ci,title,scale) in zip(axs.flat,panels):
            for i,m in enumerate(('G','J','C','R')):
                v=metrics[m][key][field]*scale;bounds=metrics[m][key][ci]
                ax.plot(i,v,'o',color=f'C{i}')
                ax.vlines(i,bounds['low']*scale,bounds['high']*scale,color=f'C{i}')
            ax.set_xticks(range(4),('G','J','C','R'));ax.set_xlim(-.35,3.35)
            ax.set_title(title);ax.grid(alpha=.2)
            if key=='accuracy' and field=='mean':
                ax.set_ylim(90,101);ax.set_ylabel('Percent (axis starts at 90%)')
            if field=='difference_vs_G':ax.axhline(0,color='gray',lw=.8,ls='--')
            if field=='ratio_vs_G':ax.axhline(1,color='gray',lw=.8,ls='--')
        effects.suptitle(ds.upper()+' - paired question bootstrap, 95% intervals',fontsize=15,y=.97)
        effects.text(.5,.025,'Accuracy/length: 100 questions x 3 repeats. Latency: separate serial runs on 20 test questions x 3 repeats.',ha='center',fontsize=10)
        effects.savefig(destination/(ds+'_effects_readable.png'),dpi=160)
        pages.savefig(effects)
        plt.close(effects)
        costs,axs=plt.subplots(1,2,figsize=(12,5))
        costs.subplots_adjust(left=.08,right=.97,bottom=.20,top=.85,wspace=.27)
        for i,m in enumerate(('G','J','C','R')):
            v=metrics[m];accuracy=100*v['accuracy']['mean']
            for repeat,q in enumerate(v['queue_observations']):
                axs[0].scatter(q['queue_seconds']/60,accuracy,color=f'C{i}',
                    marker=('o','s','^')[repeat],label=m if repeat==0 else None)
            axs[1].scatter(v['model_dense_matmul_flops_estimate']/1e15,accuracy,color=f'C{i}',label=m)
        axs[0].set_xlabel('Single-GPU 100-request queue time (minutes)')
        axs[1].set_xlabel('Estimated dense matmul PFLOPs (300 requests)')
        for ax in axs:
            ax.set_ylabel('Accuracy (%)');ax.set_ylim(96,98);ax.grid(alpha=.2);ax.legend(loc='lower left')
        costs.suptitle(ds.upper()+' - full decoding cost versus accuracy',fontsize=15,y=.95)
        costs.text(.5,.035,'All rollout and cross-scoring work included. Queue markers are 3 observations, not 300 timing samples.\nFLOPs are padded-shape dense matmul estimates, not hardware-profiler measurements.',ha='center',fontsize=9)
        costs.savefig(destination/(ds+'_cost_readable.png'),dpi=160)
        pages.savefig(costs)
        plt.close(costs)
plt.close(fig)
print(json.dumps({'validated_branch_decisions':dict(method_decisions),'summary_path':str(destination/'supplemental_metrics.json')},indent=2))
for ds,v in summary['datasets'].items():
    print(ds,json.dumps({k:v[k] for k in ['branch_decisions','questions_R_shorter','questions_R_longer','position_breakeven','accuracy_changes_vs_G','latency_subset_descriptive']},ensure_ascii=False))
