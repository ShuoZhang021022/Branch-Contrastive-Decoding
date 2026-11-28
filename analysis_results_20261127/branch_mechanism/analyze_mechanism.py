"""Reveal sealed annotations and summarize event-weighted mechanism evidence."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
write=lambda name,value:(BASE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
seal=read(BASE/'annotation_seal.json')
for name,digest in seal['sha256'].items():
    assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest,name
annotations={a['blind_id']:a for a in read(BASE/'annotations_frozen.json')}
key=read(BASE/'review_key_private.json')
events={}
with (BASE/'events_private.jsonl').open(encoding='utf-8') as stream:
    for line in stream:
        row=json.loads(line);events[row['event_id']]=row
assert len(events)==22012
joined=[]
for k in key:
    e=events[k['event_id']];a=annotations[k['blind_id']]
    competitor=e['strongest_competitor'];binding=a['rivals'][str(competitor)]
    joined.append(dict(**k,selected=e['selected'],strongest_competitor=competitor,
        binding_annotation=binding,rivals=a['rivals'],rationale=a['rationale'],
        selected_block=e['candidates'][e['selected']]['own_block'],
        strongest_rival_cross=e['candidates'][competitor]['selected_future_after_this_root'],
        prefix=e['prefix'],phase=e['phase'],
        selected_diagonal_logp=e['selected_diagonal_logp'],strongest_competitor_logp=e['strongest_competitor_logp']))
write('review_revealed.json',joined)
groups={}
for ds in ('gsm8k','math500','pooled'):
    for stratum in ('top_decile','uniform_all'):
        subset=[x for x in joined if (ds=='pooled' or x['dataset']==ds) and x['stratum']==stratum]
        labels=Counter(x['binding_annotation']['label'] for x in subset)
        groups[ds+'/'+stratum]=dict(n=len(subset),label_counts={c:labels[c] for c in ('L','S','M','D','U')},
            surface_labels=sum(labels[c] for c in ('L','S')),
            visible_incompatibility_counts=dict(Counter(x['binding_annotation']['visible_surface_incompatibility'] for x in subset)),
            high_confidence_surface_incompatibility=sum(x['binding_annotation']['label'] in ('L','S') and
                x['binding_annotation']['confidence']=='H' and x['binding_annotation']['visible_surface_incompatibility']=='Y' for x in subset),
            both_rivals_labeled_surface=sum(all(v['label'] in ('L','S') for v in x['rivals'].values()) for x in subset),
            distinct_questions=len({x['question_id'] for x in subset}),
            distinct_trajectories=len({(x['question_id'],x['seed']) for x in subset}),
            phase_counts=dict(Counter(x['phase'] for x in subset)),
            selected_score_range=[min(x['selected_score'] for x in subset),max(x['selected_score'] for x in subset)])
full={}
for ds in ('gsm8k','math500'):
    population=[e for e in events.values() if e['dataset']==ds]
    population.sort(key=lambda e:(-e['selected_score'],e['event_id']))
    top=population[:int(np.ceil(len(population)*.1))]
    qcounts=Counter(e['question_id'] for e in population)
    full[ds]={}
    for name,subset in [('all',population),('top_decile',top)]:
        score=np.array([e['selected_score'] for e in subset])
        roots=Counter(e['candidates'][e['selected']]['root'] for e in subset)
        blocks=Counter(e['candidates'][e['selected']]['own_block'] for e in subset)
        starts=sum(e['candidates'][e['selected']]['own_block'].strip().lower().startswith('let me ') for e in subset)
        full[ds][name]=dict(events=len(subset),phase_counts=dict(Counter(e['phase'] for e in subset)),
            selected_score_quantiles=dict(zip(('min','p25','median','p75','max'),map(float,np.percentile(score,[0,25,50,75,100])))),
            median_own_logp=float(np.median([e['selected_diagonal_logp'] for e in subset])),
            median_strongest_rival_logp=float(np.median([e['strongest_competitor_logp'] for e in subset])),
            literal_let_me_prefix_count=starts,literal_let_me_prefix_fraction=starts/len(subset),
            literal_prefix_note='Exact case-insensitive prefix after stripping whitespace; not a redundancy label.',
            top_selected_roots=roots.most_common(15),top_selected_blocks=blocks.most_common(15),
            selected_all_digit_root_count=sum(e['candidates'][e['selected']]['root'].strip().isdigit() for e in subset))
    full[ds]['event_concentration']=dict(distinct_questions=len(qcounts),
        largest_five_questions=qcounts.most_common(5),top_five_fraction=sum(v for _,v in qcounts.most_common(5))/len(population))
summary=dict(scope='Exploratory, single assistant annotator; 100 event samples with 200 rival comparisons. No new model forward calls.',
    primary_unit='After sealing all 200 rival labels, each event is categorized using its strongest competitor, the actual max-denominator term in R.',
    annotation_seal=seal,full_population=full,sample_groups=groups,
    interpretations_not_supported=['Exact fraction of log-ratio caused by lexical/syntactic effects','Causal effect of a branch on total remaining generation','Population absence of reasoning-direction events','Treating model-assisted labels as independent human ground truth'],
    labeling_limits='Word completion and malformed substitutions are directly visible evidence. Fluent substitutions labeled S only show expression-level differences, not a demonstrated syntax penalty. Some M cases also have surface mismatch. Five-token windows limit strategy identification.',
    sampling_limits='Event-weighted sampling, with multiple events per question/trajectory; pooled table allocates equal sample counts to datasets and is not an event-frequency-weighted estimate across all 22012 events. The uniform-all sample can contain top-decile events; do not treat it as a low-score-only control.')
write('mechanism_summary.json',summary)

fig,axes=plt.subplots(1,2,figsize=(13,5))
fig.subplots_adjust(left=.07,right=.98,bottom=.25,top=.83,wspace=.30)
label_names={'L':'Lexical / token boundary','S':'Syntax / expression','M':'Local mathematical content','D':'Explicit reasoning direction','U':'Uncertain'}
colors={'L':'#7E57C2','S':'#4094B6','M':'#DD9951','D':'#47936A','U':'#999999'}
group_order=['gsm8k/top_decile','gsm8k/uniform_all','math500/top_decile','math500/uniform_all']
bottom=np.zeros(4)
for c in ('L','S','M','D','U'):
    vals=np.array([groups[g]['label_counts'][c] for g in group_order])
    axes[0].bar(np.arange(4),vals,bottom=bottom,color=colors[c],label=label_names[c])
    for i,v in enumerate(vals):
        if v:axes[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center',color='white',weight='bold')
    bottom+=vals
axes[0].set_xticks(np.arange(4),['GSM8K\nTop 10%','GSM8K\nUniform all','MATH-500\nTop 10%','MATH-500\nUniform all'])
axes[0].set_ylabel('Annotated events (25 per group)');axes[0].set_ylim(0,26)
axes[0].set_title('Visible difference against strongest competitor')
for ds,color,name in [('gsm8k','#276C94','GSM8K'),('math500','#C87339','MATH-500')]:
    vals=[e['selected_score'] for e in events.values() if e['dataset']==ds]
    axes[1].hist(vals,bins=40,density=True,histtype='step',linewidth=2,color=color,label=name)
axes[1].set_xlabel('Selected maximin log-likelihood ratio (nats)')
axes[1].set_ylabel('Density');axes[1].set_title('All 22,012 R branch events');axes[1].legend()
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False,fontsize=9)
fig.suptitle('Exploratory mechanism audit: blinded model-assisted text labels',fontsize=14)
fig.text(.5,.025,'Labels describe text evidence, not numerical attribution. Events cluster within questions; no causal claim.',ha='center',fontsize=9)
fig.savefig(BASE/'mechanism_overview.png',dpi=170)
plt.close(fig)
print(json.dumps({'sample_groups':groups,'full_population':{ds:{k:{kk:vv for kk,vv in v.items() if kk not in ('top_selected_roots','top_selected_blocks')} for k,v in d.items()} for ds,d in full.items()}},ensure_ascii=False,indent=2))
print('SELECTED ILLUSTRATIVE SAMPLED CASES')
for bid in ('B009','B011','B025','B048','B052','B061','B071','B088','B092','B094','B100'):
    x=next(x for x in joined if x['blind_id']==bid)
    print(json.dumps({k:x[k] for k in ('blind_id','dataset','stratum','selected_score','selected_block','strongest_rival_cross','binding_annotation','selected_diagonal_logp','strongest_competitor_logp')},ensure_ascii=False))
