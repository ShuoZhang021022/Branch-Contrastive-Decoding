"""Copy-on-write prefix snapshots; no cross-request sharing or prefix re-prefill.

Each committed request has growable KV buffers. Forks hold read-only views of the
existing prefix and write small private tails. Only the winning tail is copied
back into the committed buffers. Attention packing copies are real timed work.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class View:
    # Each layer is a tuple of (keys, values) segments, each [heads, length, dim].
    layers: tuple
    length: int


class KV:
    def __init__(self, parent=None, allocation_block=256):
        self.parent = parent
        self.block = allocation_block
        self.buffers = []
        self.used = 0
        self.capacity = 0
        self.copied_bytes = 0

    @property
    def length(self):
        return (self.parent.length if self.parent else 0) + self.used

    def snapshot(self):
        n = len(self.buffers) or (len(self.parent.layers) if self.parent else 0)
        layers = []
        for layer in range(n):
            parts = self.parent.layers[layer] if self.parent else ()
            if self.used:
                k, v = self.buffers[layer]
                parts = parts + ((k[:, :self.used], v[:, :self.used]),)
            layers.append(parts)
        return View(tuple(layers), self.length)

    def fork(self):
        return KV(self.snapshot(), allocation_block=8)

    def reserve(self, n, layers, prototype):
        target = self.used + n
        if target <= self.capacity:
            return
        cap = ((target + self.block - 1) // self.block) * self.block
        heads, _, dim = prototype.shape
        new = []
        for layer in range(layers):
            pair = tuple(torch.empty((heads, cap, dim), device=prototype.device, dtype=prototype.dtype) for _ in range(2))
            if self.used:
                for dest, src in zip(pair, self.buffers[layer]):
                    dest[:, :self.used].copy_(src[:, :self.used])
                    self.copied_bytes += src[:, :self.used].numel() * src.element_size()
            new.append(pair)
        self.buffers = new
        self.capacity = cap

    def write_layer(self, layer, k, v, layers):
        self.reserve(k.shape[-2], layers, k)
        for dest, src in zip(self.buffers[layer], (k, v)):
            dest[:, self.used:self.used + src.shape[-2]].copy_(src)

    def finish(self, n):
        self.used += n

    @torch.inference_mode()
    def commit_from(self, selected):
        """Copy selected suffix only. Prefix bytes are never recomputed.

        Backend.forward creates these buffers in inference mode. Commit is
        called by ordinary Python decoding/diagnostic code after forward exits,
        so its in-place writes must enter inference mode themselves.
        """
        old = self.length
        view = selected.snapshot()
        if self.parent is not None or view.length < old:
            raise ValueError("Only a committed root cache can absorb a descendant")
        count = view.length - old
        if count == 0:
            return
        for layer, parts in enumerate(view.layers):
            skip = old
            tails_k, tails_v = [], []
            for k, v in parts:
                if skip >= k.shape[-2]:
                    skip -= k.shape[-2]
                    continue
                tails_k.append(k[:, skip:])
                tails_v.append(v[:, skip:])
                skip = 0
            k = torch.cat(tails_k, dim=-2)
            v = torch.cat(tails_v, dim=-2)
            self.write_layer(layer, k, v, len(view.layers))
            self.copied_bytes += (k.numel() + v.numel()) * k.element_size()
        self.finish(count)

