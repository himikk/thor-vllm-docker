# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot-pool (CLOCK) cache for the Qwen4Exp PLE disk-offload table.

This file is installed by the `qwen4-thor-ple-cache` mod.  It ports the host
half of NemoClaw-Thor's `qwen4exp-ple-disk` overlay (vLLM 0.33,
`ple_disk_cache.py`) onto the 0.34 upstream `Qwen4ExpPLEDiskOffloadEmbedding`
staging API.  The NumPy-only parts live in `ple_slot_cache_host.py`.

Enabled with ``VLLM_PLE_DISK_CACHE_GB=<GiB>`` (or
``VLLM_PLE_DISK_CACHE_SLOTS``); ``Qwen4ExpNGramEmbedding.__init__`` selects
this class only when one of them is set, so the uncached path stays stock.

- The GPU holds a pool of ``slots`` table rows in stored form (packed NVFP4
  values and block scales).  Slot 0 is reserved and zero: it is never a table
  row and serves rows this rank does not own.
- The host keeps the index (``ClockSlotCache``): row -> slot in a direct
  int32 array (0 = not cached), slot -> row, a CLOCK reference bit and a pin
  count per slot.
- A step dedups the ids, pins the step's whole union of rows (hits first, so
  a miss of the same step never evicts a hit), claims CLOCK slots for the
  misses and reads only the missed rows.  Hits cost no disk read and no row
  upload: the upload is the per-id slot map (4 B per id) plus the missed
  rows' slots and bytes.  The decode then runs against the pools with the
  slot map as the ids, before the graph: the captured segments only read the
  result, exactly as they read upstream's staging buffers.
- Step-sized batches (decode, MTP verify, a few sequences) read misses as
  page-aligned, sorted, merged ``pread`` ranges: one non-blocking pass
  (``RWF_NOWAIT``) on the calling thread takes what the page cache holds;
  the reads that must wait for the disk run on up to
  ``VLLM_PLE_DISK_READERS`` threads.
- Prefill chunks (more than ``VLLM_PLE_DISK_CACHE_MAX_TOKENS`` tokens) skip
  the pool and use upstream's staging: their rows are cold, so a pool fill
  buys nothing and its scattered reads are an order of magnitude slower than
  upstream's dedup + ``fadvise``/``pread`` loop on a cold table.

Every miss is read from the table on disk; nothing is dropped or
approximated, so the decoded rows equal the uncached path's.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from vllm.logger import init_logger

from ..common.ngram_embedding import Qwen4ExpPLENvFp4EmbeddingMethod
from .ngram_embedding import Qwen4ExpPLEDiskOffloadEmbedding
from .ple_slot_cache_host import (
    ENV_CACHE_GB,
    ENV_CACHE_MAX_TOKENS,
    ENV_CACHE_SLOTS,
    ENV_FADV_RANDOM,
    ENV_READERS,
    ENV_STATS_SEC,
    ClockSlotCache,
    PreadReader,
    env_int,
    plan_reads,
    ple_cache_slots,
)

logger = init_logger(__name__)


class Qwen4ExpPLESlotCacheEmbedding(Qwen4ExpPLEDiskOffloadEmbedding):
    """Disk-offload PLE embedding whose lookups run through a slot pool.

    Overrides upstream's per-token staging: `stage_rows` (which the model
    state calls before the forward, outside any graph) claims slots, reads
    only the missed rows, scatters them into the pool and decodes the step
    into `_output`.  `staged_rows` then only hands that buffer to the graph.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            embedding_method=embedding_method,
            num_ngram_heads=num_ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=reduce_results,
        )
        if not self._nvfp4:
            raise NotImplementedError(
                "the PLE slot cache supports NVFP4 tables only; unset "
                f"{ENV_CACHE_GB} to use the stock disk-offload path"
            )
        self._num_heads = num_ngram_heads
        self._max_ids = max_total_tokens * num_ngram_heads
        self._plane_bytes = {
            "weight": self.weight.shape[1],
            "weight_scale": self.weight_scale.shape[1],
        }
        row_total = sum(self._plane_bytes.values())
        num_rows = self.org_vocab_size
        slots = ple_cache_slots(row_total)
        need = min(num_rows, self._max_ids) + 1
        if slots < need:
            raise ValueError(
                f"{ENV_CACHE_GB}/{ENV_CACHE_SLOTS} gives {slots} PLE slots, but "
                f"one step can need {need}; raise it (1 GiB holds "
                f"{2**30 // row_total} rows)"
            )
        device = self.weight.device
        pin = self.weight.is_cuda
        self._num_slots = slots
        self._cache = ClockSlotCache(num_rows, slots)
        self._pool_weight = torch.zeros(
            slots, self._plane_bytes["weight"], dtype=torch.uint8, device=device
        )
        self._pool_scale = torch.zeros(
            slots, self._plane_bytes["weight_scale"], dtype=torch.uint8, device=device
        )
        # Per-step upload: the slot map for every id, then the missed rows.
        self._slot_map_host = torch.empty(
            self._max_ids, dtype=torch.int32, device="cpu", pin_memory=pin
        )
        self._slot_map_dev = torch.empty(self._max_ids, dtype=torch.int32, device=device)
        self._slots_host = torch.empty(
            self._max_ids, dtype=torch.int64, device="cpu", pin_memory=pin
        )
        self._slots_dev = torch.empty(self._max_ids, dtype=torch.int64, device=device)
        self._miss_host = torch.empty(
            self._max_ids,
            self._plane_bytes["weight"],
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )
        self._miss_scale_host = torch.empty(
            self._max_ids,
            self._plane_bytes["weight_scale"],
            dtype=torch.uint8,
            device="cpu",
            pin_memory=pin,
        )
        self._miss_dev = torch.empty_like(self._miss_host, device=device)
        self._miss_scale_dev = torch.empty_like(self._miss_scale_host, device=device)
        self._np_slot_map = self._slot_map_host.numpy()
        self._np_slots = self._slots_host.numpy()
        self._np_miss = self._miss_host.numpy()
        self._np_miss_scale = self._miss_scale_host.numpy()
        # Prefill chunks read mostly cold rows, so they skip the pool and use
        # upstream's staging (dedup + thread-free fadvise/pread), which is an
        # order of magnitude faster on a cold table.  The branch must depend
        # on `num_tokens` only: a CUDA-graph bucket has to capture the same
        # branch it will replay.
        self._cache_max_tokens = env_int(ENV_CACHE_MAX_TOKENS, 32)
        # Set by `stage_rows` for this step's `num_tokens`; a captured graph
        # replays the branch its bucket was captured with.
        self._compact = False
        self._readers = env_int(ENV_READERS, 4)
        self._reader: PreadReader | None = None
        self._file_of: dict[str, np.ndarray] = {}
        self._base_of: dict[str, np.ndarray] = {}
        self._stats_sec = env_int(ENV_STATS_SEC, 0)
        self._stats_next = time.monotonic() + self._stats_sec
        self._bypass_tokens = 0
        self._stats = dict.fromkeys(
            ("ids", "unique", "hits", "misses", "evictions", "ms"), 0
        )
        logger.info(
            "PLE disk: slot-pool cache %d slots (%0.2f GiB GPU, %0.2f GiB host "
            "index), %d readers, %d checkpoint rows",
            slots,
            slots * row_total / 2**30,
            num_rows * 4 / 2**30,
            self._readers,
            num_rows,
        )

    # -- loading ---------------------------------------------------------

    def bind_file_shards(self) -> None:
        super().bind_file_shards()
        if not self._fds:
            return
        fds = sorted({int(fd) for pair in self._sources.values() for fd in pair[0]})
        self._reader = PreadReader(fds, self._readers, env_int(ENV_FADV_RANDOM, 0) != 0)
        index = {fd: number for number, fd in enumerate(fds)}
        for name, (shard_fds, bases) in self._sources.items():
            self._file_of[name] = np.asarray(
                [index[int(fd)] for fd in shard_fds], np.int64
            )
            self._base_of[name] = bases.numpy().astype(np.int64, copy=False)

    # -- staging ---------------------------------------------------------

    def stage_rows(self, num_tokens: int) -> None:
        """Claim slots, read the misses and upload the step's pool updates."""
        start = time.perf_counter()
        num_ids = num_tokens * self._num_heads
        if not num_ids:
            return
        if self._reader is None:
            # Dummy load format: no checkpoint files, serve the zero slot.
            self._output[:num_tokens].zero_()
            return
        if num_tokens > self._cache_max_tokens:
            self._bypass_tokens += num_tokens
            # Prefill: upstream's staging and upstream's decode, untouched.
            self._compact = True
            super().stage_rows(num_tokens)
            return
        self._compact = False
        ids = self._host_ids[:num_tokens].flatten().numpy()
        unique, inverse = np.unique(ids, return_inverse=True)
        evictions = self._cache.evictions
        slots, miss = self._cache.reserve(unique)
        self._np_slot_map[:num_ids] = slots[inverse]
        miss_rows = unique[miss]
        num_misses = miss_rows.size
        if num_misses:
            self._np_slots[:num_misses] = slots[miss]
            try:
                self._read_miss_rows(miss_rows)
            except BaseException:
                self._cache.rollback(unique, slots, miss)
                raise
        # The decode runs here, before the graph: the captured segments then
        # only read `_output`.  Localising it keeps the step's kernels off the
        # graph path, which is what upstream's own staging does.
        self._upload(num_ids, num_misses)
        self._decode_pool(num_tokens, num_ids)
        self._cache.release(slots)
        self._account(num_ids, unique.size, num_misses, start, evictions)

    def staged_rows(self, num_tokens: int) -> torch.Tensor:
        """This step's embeddings, decoded by `stage_rows` before the graph."""
        if self._compact:
            return super().staged_rows(num_tokens)
        return self._output[:num_tokens].flatten(-2)

    def _decode_pool(self, num_tokens: int, num_ids: int) -> None:
        """Decode the step from the pools through its slot map."""
        Qwen4ExpPLENvFp4EmbeddingMethod.decode_rows(
            self._pool_weight,
            self._pool_scale,
            self.weight_scale_2,
            self._slot_map_dev[:num_ids],
            self._output[:num_tokens],
            0,
            self._num_slots,
        )

    def _locate(self, name: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """File index and byte offset of every row of one plane."""
        shard = rows // self._shard_size
        local = rows - shard * self._shard_size
        offset = self._base_of[name][shard] + local * self._plane_bytes[name]
        return self._file_of[name][shard], offset

    def _read_miss_rows(self, rows: np.ndarray) -> None:
        """Read this step's missed rows through the page-aligned planner."""
        outs = (self._np_miss, self._np_miss_scale)
        located = [self._locate(name, rows) for name in self._plane_bytes]
        plan = plan_reads(
            np.concatenate([file for file, _ in located]),
            np.concatenate([offset for _, offset in located]),
            np.concatenate(
                [np.full(rows.size, size, np.int64) for size in self._plane_bytes.values()]
            ),
            self._reader.file_end,
            os.sysconf("SC_PAGESIZE"),
        )
        positions = plan.source.reshape(len(outs), rows.size)
        for base, end in self._reader.read_waves(plan):
            for plane_index, out in enumerate(outs):
                position = positions[plane_index]
                inside = np.flatnonzero((position >= base) & (position < end))
                if inside.size:
                    local = position[inside] - base
                    out[inside] = self._reader.buffer[
                        local[:, None] + np.arange(out.shape[1])
                    ]

    def _upload(self, num_ids: int, num_misses: int) -> None:
        """Upload the step's slot map and missed rows, scatter them into the pool."""
        slot_map = self._slot_map_dev[:num_ids]
        slot_map.copy_(self._slot_map_host[:num_ids], non_blocking=True)
        if num_misses:
            slots = self._slots_dev[:num_misses]
            slots.copy_(self._slots_host[:num_misses], non_blocking=True)
            self._miss_dev[:num_misses].copy_(
                self._miss_host[:num_misses], non_blocking=True
            )
            self._miss_scale_dev[:num_misses].copy_(
                self._miss_scale_host[:num_misses], non_blocking=True
            )
            self._pool_weight.index_copy_(0, slots, self._miss_dev[:num_misses])
            self._pool_scale.index_copy_(0, slots, self._miss_scale_dev[:num_misses])

    def _account(
        self, num_ids: int, unique: int, misses: int, start: float, evictions: int
    ) -> None:
        stats = self._stats
        stats["ids"] += num_ids
        stats["unique"] += unique
        stats["hits"] += unique - misses
        stats["misses"] += misses
        stats["evictions"] += self._cache.evictions - evictions
        stats["ms"] += (time.perf_counter() - start) * 1e3
        if not self._stats_sec or time.monotonic() < self._stats_next:
            return
        logger.info(
            "PLE disk stats: %d ids, %d unique (%d hit %0.1f%%), %d misses, "
            "%d evictions, %d preads (%d waited for the disk), %0.1f MiB read, "
            "%0.2f ms/lookup, %d/%d slots used, %d bypass tokens",
            stats["ids"],
            stats["unique"],
            stats["hits"],
            100.0 * stats["hits"] / max(stats["unique"], 1),
            stats["misses"],
            stats["evictions"],
            self._reader.read_calls,
            self._reader.disk_reads,
            self._reader.read_bytes / 2**20,
            stats["ms"] / max(stats["unique"], 1),
            self._cache.used,
            self._num_slots,
            self._bypass_tokens,
        )
        self._stats_next = time.monotonic() + self._stats_sec
        self._bypass_tokens = 0
        self._stats = dict.fromkeys(stats, 0)
        self._reader.read_calls = 0
        self._reader.disk_reads = 0
        self._reader.read_bytes = 0


__all__ = ["Qwen4ExpPLESlotCacheEmbedding"]
