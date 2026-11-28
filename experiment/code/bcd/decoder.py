from __future__ import annotations

from dataclasses import asdict
import time
import torch

from .backend import Forward
from .cache import KV
from .policy import Policy, candidates, choose, entropy, generator, raw_logprobs, sample


def decode(request_id, prompt_ids, method, seed, eos_ids, device, policy=Policy(),
           threshold=None, calibrate=False, prefill_chunk=256):
    """Coroutine yielding model operations; accepts their logits in the same order."""
    if method not in ('G','J','C','R') or (calibrate and method != 'G'):
        raise ValueError('Invalid method/calibration combination')
    if method != 'G' and threshold is None:
        raise ValueError('Lookahead requires a frozen development threshold')
    main = KV()
    logits = None
    for start in range(0,len(prompt_ids),prefill_chunk):
        values = yield [Forward(main,prompt_ids[start:start+prefill_chunk],'prefill',request_id,True)]
        logits = values[0][-1]
    if logits is None:
        raise ValueError('Empty prompt')
    rng = generator(device,request_id,method,seed,'ordinary')
    output, trace, entropies = [], [], []
    stats = dict(decision_boundaries=0,ordinary_steps=0,branch_events=0,
                 entropy_exceedances=0,eos_candidate_guards=0,budget_guards=0,
                 sampled_rollout_tokens=0,committed_branch_tokens=0)
    eos_ids = set(eos_ids)
    while len(output) < policy.max_output:
        stats['decision_boundaries'] += 1
        lp = raw_logprobs(logits) if method != 'G' or calibrate else None
        h = entropy(lp) if lp is not None else None
        if calibrate:
            entropies.append(h)
        branch = False
        roots = []
        if method != 'G' and h > threshold:
            stats['entropy_exceedances'] += 1
            roots = candidates(lp,policy.k)
            if eos_ids.intersection(roots):
                stats['eos_candidate_guards'] += 1
            elif policy.max_output-len(output) < policy.horizon+1:
                stats['budget_guards'] += 1
            else:
                branch = True
        if not branch:
            token = sample(logits,policy,rng)
            output.append(token)
            stats['ordinary_steps'] += 1
            if token in eos_ids or len(output) == policy.max_output:
                break
            values = yield [Forward(main,[token],'ordinary',request_id)]
            logits = values[0][-1]
            continue

        event = stats['branch_events']
        stats['branch_events'] += 1
        roots_lp = [float(lp[a].item()) for a in roots]
        root_cache = [main.fork() for _ in roots]
        root_values = yield [Forward(cache,[a],'rollout_root',request_id) for cache,a in zip(root_cache,roots)]
        root_lps = [raw_logprobs(v[-1]) for v in root_values]
        current = [v[-1] for v in root_values]
        # Root snapshots remain immutable while their continuations grow.
        tails = [cache.fork() for cache in root_cache]
        streams = [generator(device,request_id,method,seed,'fork',event,i) for i in range(policy.k)]
        futures = [[] for _ in roots]
        ell = [[None]*policy.k for _ in roots]
        diagonal = [0.0]*policy.k
        active = list(range(policy.k))
        for step in range(policy.horizon):
            next_active, operations = [], []
            for i in active:
                token = sample(current[i],policy,streams[i])
                futures[i].append(token)
                step_lp = root_lps[i] if step == 0 else raw_logprobs(current[i])
                diagonal[i] += float(step_lp[token].item())
                if token not in eos_ids and step+1 < policy.horizon:
                    next_active.append(i)
                    operations.append(Forward(tails[i],[token],'rollout_tail',request_id))
            if not operations:
                break
            values = yield operations
            for i,value in zip(next_active,values):
                current[i] = value[-1]
            active = next_active
        for i in range(policy.k):
            ell[i][i] = diagonal[i]
        if method == 'R':
            operations, pairs = [], []
            for j in range(policy.k):
                for i in range(policy.k):
                    if i == j:
                        continue
                    # Score the same token IDs; no retokenization, extra sampling or root term.
                    ell[j][i] = float(root_lps[j][futures[i][0]].item())
                    if len(futures[i]) > 1:
                        operations.append(Forward(root_cache[j].fork(),futures[i][:-1],'cross',request_id))
                        pairs.append((j,i))
            if operations:
                values = yield operations
                for (j,i),value in zip(pairs,values):
                    cross_lp = raw_logprobs(value)
                    targets = torch.tensor(futures[i][1:],device=cross_lp.device)
                    ell[j][i] += float(cross_lp.gather(-1,targets[:,None]).sum(dtype=torch.float64).item())
        selected, scores = choose(method,roots_lp,ell)
        trace.append(dict(event=event,output_offset=len(output),prefix_length=main.length,
                          entropy=h,roots=roots,root_logprobs=roots_lp,futures=futures,
                          ell=ell,scores=scores,selected=selected))
        stats['sampled_rollout_tokens'] += sum(map(len,futures))
        block = [roots[selected]]+futures[selected]
        output.extend(block)
        stats['committed_branch_tokens'] += len(block)
        # Whole block committed, even though the final token has not entered the KV cache.
        if block[-1] in eos_ids or len(output) == policy.max_output:
            break
        main.commit_from(tails[selected])
        # Do not keep discarded prefixes/tails alive across subsequent growth of main.
        del root_cache, tails, root_values, root_lps, current
        values = yield [Forward(main,[block[-1]],'winner_finalize',request_id)]
        logits = values[0][-1]
    stats['committed_tokens'] = len(output)
    stats['discarded_rollout_tokens'] = stats['sampled_rollout_tokens'] - sum(len(t['futures'][t['selected']]) for t in trace)
    stats['discarded_root_tokens'] = (policy.k-1)*stats['branch_events']
    stats['cache_copy_bytes_main'] = main.copied_bytes
    assert len(output) == stats['ordinary_steps']+stats['committed_branch_tokens']
    return dict(output_ids=output,trace=trace,stats=stats,entropy_samples=entropies,
                ended_by_eos=output[-1] in eos_ids,
                truncated=len(output)==policy.max_output and output[-1] not in eos_ids)


def run_queue(backend, tokenizer, records, queue, threshold, policy, prompt_suffix,
              prefill_chunk=256, on_complete=None):
    """Continuous admission of requests; batch ready forward operations on one GPU.

    One active queue per worker. Each active request yields all its independent
    branch operations; the scheduler batches across requests and branches without
    changing logical sampling streams. No thread shares a mutable request cache.
    """
    pending = iter(records)
    active, completed = [], []
    backend.reset_ledger()
    backend.sync()
    queue_start_wall, queue_start = time.time(), time.perf_counter()
    if backend.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(backend.device)

    def admit(record):
        started = time.perf_counter()
        ids = tokenizer.apply_chat_template(
            [{'role':'user','content':record['problem']+'\n\n'+prompt_suffix}],
            tokenize=True,add_generation_prompt=True,enable_thinking=True)
        if len(ids)+policy.max_output > backend.config.max_position_embeddings:
            raise ValueError(f"{record['id']}: input + output cap exceeds native model context; no truncation")
        co = decode(record['id'],ids,queue['method'],queue['seed'],
                    queue['eos_ids'],backend.device,policy,threshold,
                    calibrate=queue['stage']=='calibration',prefill_chunk=prefill_chunk)
        return dict(co=co,ops=next(co),record=record,prompt_ids=ids,start=started)

    def refill():
        while len(active)<queue['concurrency']:
            record = next(pending,None)
            if record is None:
                break
            active.append(admit(record))

    refill()
    while active:
        ready = {}
        returns = {id(item):[None]*len(item['ops']) for item in active}
        for item in active:
            for index,op in enumerate(item['ops']):
                key = (len(op.tokens),op.last_only)
                ready.setdefault(key,[]).append((item,index,op))
        for key in sorted(ready):
            batch = ready[key]
            for start in range(0,len(batch),backend.max_batch):
                chunk = batch[start:start+backend.max_batch]
                values = backend.forward([entry[2] for entry in chunk])
                for (item,index,_),value in zip(chunk,values):
                    returns[id(item)][index] = value
        remaining = []
        for item in active:
            try:
                item['ops'] = item['co'].send(returns[id(item)])
                remaining.append(item)
            except StopIteration as stop:
                result = stop.value
                result['text'] = tokenizer.decode(result['output_ids'],skip_special_tokens=False)
                backend.sync()  # Completion is GPU-finished, not merely enqueued.
                finish = time.perf_counter()
                result.update(question_id=item['record']['id'],dataset=queue['dataset'],
                              method=queue['method'],seed=queue['seed'],queue_id=queue['id'],
                              stage=queue['stage'],prompt_tokens=len(item['prompt_ids']),
                              prompt_ids=item['prompt_ids'],
                              request_seconds=finish-item['start'],
                              admission_offset_seconds=item['start']-queue_start,
                              completion_offset_seconds=finish-queue_start,
                              counters=dict(backend.by_request[item['record']['id']]))
                completed.append(result)
                if on_complete:
                    on_complete(result)
        active = remaining
        refill()
    backend.sync()
    elapsed = time.perf_counter()-queue_start
    end_wall = time.time()
    ledger = backend.finish_ledger()
    return completed, dict(queue_seconds=elapsed,start_unix=queue_start_wall,end_unix=end_wall,
                           requests=len(completed),requests_per_second=len(completed)/elapsed,
                           committed_tokens_per_second=sum(r['stats']['committed_tokens'] for r in completed)/elapsed,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device) if backend.device.type=='cuda' else None,
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(backend.device) if backend.device.type=='cuda' else None,
                           estimated_dense_matmul_flops=sum(x['estimated_dense_matmul_flops'] for x in ledger)), ledger

