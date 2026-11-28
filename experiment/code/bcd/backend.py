from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import math
import time
import torch
from transformers.cache_utils import Cache

from .cache import KV


@dataclass
class Forward:
    cache: KV
    tokens: list[int]
    kind: str
    request: str
    last_only: bool = False


class AttentionCache(Cache):
    """HF Cache adapter: pack ragged prefixes one layer at a time.

    Real positions are contiguous per row. Left padding is never stored back.
    The supplied 4D causal mask is explicit; position_ids use true prefix lengths.
    """
    def __init__(self, ops, layers, past_max, query_max):
        super().__init__(layers=[])
        self.ops = ops
        self.n_layers = layers
        self.past_max = past_max
        self.query_max = query_max
        self.prefixes = [op.cache.snapshot() for op in ops]

    def get_seq_length(self, layer_idx=0):
        return self.past_max

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return self.past_max + self.query_max, 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Avoid a whole-prefix copy in the single-request, nonfork case.
        if len(self.ops) == 1 and self.ops[0].cache.parent is None:
            op = self.ops[0]
            n = len(op.tokens)
            op.cache.write_layer(layer_idx, key_states[0, :, :n], value_states[0, :, :n], self.n_layers)
            k, v = op.cache.buffers[layer_idx]
            total = op.cache.used + n
            return k[:, :total].unsqueeze(0), v[:, :total].unsqueeze(0)
        b, h, _, d = key_states.shape
        shape = (b, h, self.past_max + self.query_max, d)
        packed_k = key_states.new_zeros(shape)
        packed_v = value_states.new_zeros(shape)
        for row, (op, prefix) in enumerate(zip(self.ops, self.prefixes)):
            start = self.past_max - prefix.length
            if prefix.length:
                for k, v in prefix.layers[layer_idx]:
                    end = start + k.shape[-2]
                    packed_k[row, :, start:end].copy_(k)
                    packed_v[row, :, start:end].copy_(v)
                    start = end
            n = len(op.tokens)
            k = key_states[row, :, :n]
            v = value_states[row, :, :n]
            packed_k[row, :, self.past_max:self.past_max+n].copy_(k)
            packed_v[row, :, self.past_max:self.past_max+n].copy_(v)
            op.cache.write_layer(layer_idx, k, v, self.n_layers)
        return packed_k, packed_v


def flop_estimate(config, b, t, past, output_positions):
    """Dense executed-shape matmul estimate, 1 multiply-add = 2 FLOPs.

    Includes padded QKV/O, 3 SwiGLU projections, rectangular QK/AV and LM head.
    Excludes norm/activation/softmax/RoPE/cache copies; not hardware-profiler FLOPs.
    Rectangular attention is an explicit upper estimate of triangular SDPA work.
    """
    h = config.hidden_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    linear = 2 * b * t * (h*(q+2*kv) + q*h + 3*h*config.intermediate_size)
    attention = 4 * b * config.num_attention_heads * t * (past+t) * config.head_dim
    lm = 2 * b * output_positions * h * config.vocab_size
    return int(config.num_hidden_layers*(linear+attention)+lm)


class Backend:
    def __init__(self, model, max_batch=8, component_timing=False):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.max_batch = max_batch
        self.component_timing = component_timing
        self.ledger = []
        self.by_request = {}
        self.abort_event = None
        self.config = model.config
        if getattr(self.config, "sliding_window", None) and getattr(self.config, "use_sliding_window", False):
            raise ValueError("This protocol backend requires full attention")

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def reset_ledger(self):
        self.ledger = []
        self.by_request = {}

    @torch.inference_mode()
    def forward(self, ops):
        """All inputs must have the same token length and last_only flag."""
        if self.abort_event is not None and self.abort_event.is_set():
            raise InterruptedError('Peer worker failed; halt without silently dropping requests')
        if not ops or len(ops) > self.max_batch:
            raise ValueError("Invalid physical microbatch")
        if len({(len(op.tokens), op.last_only) for op in ops}) != 1:
            raise ValueError("Group operations by query length and logits policy")
        b, t = len(ops), len(ops[0].tokens)
        if not t:
            raise ValueError("Empty model operation")
        past = max(op.cache.length for op in ops)
        if any(op.cache.length+t > self.config.max_position_embeddings for op in ops):
            raise ValueError("Context exceeds model limit; no implicit truncation")
        prefix_lengths = [op.cache.length for op in ops]
        ids = torch.tensor([op.tokens for op in ops], dtype=torch.long, device=self.device)
        positions = torch.tensor(prefix_lengths, device=self.device)[:,None] + torch.arange(t, device=self.device)[None,:]
        # Positions in packed attention: left-padded past, followed by unpadded query.
        columns = torch.arange(past+t, device=self.device)
        allowed = columns[None,None,:] <= (past+torch.arange(t, device=self.device))[None,:,None]
        allowed = allowed & (columns[None,None,:] >= (past-torch.tensor(prefix_lengths, device=self.device))[:,None,None])
        mask = allowed[:,None,:,:]
        cache = AttentionCache(ops, self.config.num_hidden_layers, past, t)
        start_event = end_event = None
        if self.component_timing and self.device.type == "cuda":
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record()
        begin = time.perf_counter()
        result = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                            cache_position=torch.arange(past,past+t,device=self.device),
                            past_key_values=cache, use_cache=True,
                            logits_to_keep=1 if ops[0].last_only else 0)
        if end_event:
            end_event.record()
        elapsed = time.perf_counter()-begin
        for op in ops:
            op.cache.finish(t)
        flops = flop_estimate(self.config,b,t,past,1 if ops[0].last_only else t)
        entry = dict(batch=b,query_positions=t,past_padded=past,real_pasts=prefix_lengths,
                     kinds=[op.kind for op in ops],requests=[op.request for op in ops],
                     processed_positions=b*t,kv_padding_positions=sum(past-p for p in prefix_lengths),
                     estimated_dense_matmul_flops=flops,host_forward_seconds=elapsed)
        if start_event:
            entry['_events']=(start_event,end_event)
        self.ledger.append(entry)
        for op in ops:
            counters = self.by_request.setdefault(op.request,Counter())
            counters[op.kind+'_positions'] += t
            counters['processed_positions'] += t
            # Exact equal row allocation of this dense padded batch estimate.
            counters['estimated_dense_matmul_flops'] += flops // b
        return [result.logits[i].detach().float() for i in range(b)]

    def finish_ledger(self):
        self.sync()
        for row in self.ledger:
            events = row.pop('_events',None)
            if events:
                row['gpu_forward_ms'] = events[0].elapsed_time(events[1])
        return self.ledger

