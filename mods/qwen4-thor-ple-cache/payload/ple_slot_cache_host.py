# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host half of the Qwen4Exp PLE slot-pool cache (NumPy only).

Ported from NemoClaw-Thor's `qwen4exp-ple-disk` overlay (vLLM 0.33,
`ple_disk_cache.py`).  Nothing here imports torch or vLLM, so it runs and is
tested outside the model: `ClockSlotCache` is the CLOCK slot index, and
`plan_reads` / `PreadReader` turn scattered row reads into page-aligned,
merged, mostly page-cache-served `pread` calls.

The GPU half lives in `ple_slot_cache.py`, which imports this module only
when the cache is enabled.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

ENV_CACHE_GB = "VLLM_PLE_DISK_CACHE_GB"
ENV_CACHE_SLOTS = "VLLM_PLE_DISK_CACHE_SLOTS"
ENV_READERS = "VLLM_PLE_DISK_READERS"
ENV_STATS_SEC = "VLLM_PLE_DISK_STATS_SEC"
ENV_CACHE_MAX_TOKENS = "VLLM_PLE_DISK_CACHE_MAX_TOKENS"
ENV_FADV_RANDOM = "VLLM_PLE_DISK_MADV_RANDOM"

MAX_READERS = 32  # as Edge-LLM's PleReadExecutor
# Host buffer for one wave of merged reads; larger miss sets read in waves.
READ_WAVE_BYTES = 64 << 20


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to ``default``."""
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def ple_cache_slots(row_bytes: int) -> int:
    """Slot count from the environment (0 = cache off), slot 0 included."""
    slots = env_int(ENV_CACHE_SLOTS, 0)
    if slots > 0:
        return slots
    try:
        gib = float(os.environ.get(ENV_CACHE_GB, "0") or 0)
    except ValueError:
        gib = 0.0
    return max(0, int(gib * 2**30) // row_bytes)


class ClockSlotCache:
    """CLOCK slot index (Edge-LLM ``PleCache``), vectorized over a batch.

    ``reserve`` pins the batch's rows and returns their slots; ``release``
    drops those pins.  The slot choice equals Edge-LLM's sequential CLOCK: the
    hand visits slots in order, skips pinned ones, takes a free or
    unreferenced slot, and clears the reference bit of referenced ones.
    """

    def __init__(self, num_rows: int, num_slots: int) -> None:
        if num_rows <= 0 or num_slots < 2 or num_slots > 2**31 - 1:
            raise ValueError(
                f"PLE cache needs 2 .. 2^31-1 slots and a nonempty table, got "
                f"{num_slots} slots for {num_rows} rows"
            )
        self.num_rows = num_rows
        self.num_slots = num_slots
        # Direct row -> slot map, 0 = not cached (slot 0 is never a row).
        # Touch every page now, so the 4 B/row are resident from the start
        # instead of growing during serving.
        self.row_slot = np.zeros(num_rows, np.int32)
        self.row_slot[::1024] = 0
        self.slot_row = np.full(num_slots, -1, np.int64)
        self.slot_ref = np.zeros(num_slots, bool)
        self.slot_pins = np.zeros(num_slots, np.int32)
        self.hand = 1
        self.used = 0
        self.evictions = 0

    def reserve(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pin sorted, unique, in-range ``rows``; return (slots int32, miss mask).

        Missed rows get CLOCK slots in row order; the caller fills them before
        any GPU work reads them, or calls ``rollback``.
        """
        if rows.size > self.num_slots - 1:
            raise ValueError(
                f"PLE cache step needs {rows.size} distinct rows, but the cache "
                f"has {self.num_slots - 1} usable slots (slot 0 is reserved); "
                f"raise {ENV_CACHE_GB} or lower --max-num-batched-tokens"
            )
        slots = self.row_slot[rows]
        miss = slots == 0
        hit_slots = slots[~miss]
        # Protect the whole union before CLOCK runs.
        self.slot_pins[hit_slots] += 1
        self.slot_ref[hit_slots] = True
        count = rows.size - hit_slots.size
        if count:
            claimed = self._claim(count)
            old = self.slot_row[claimed]
            evicted = old[old >= 0]
            self.row_slot[evicted] = 0
            self.evictions += evicted.size
            self.used += count - evicted.size
            miss_rows = rows[miss]
            self.slot_row[claimed] = miss_rows
            self.row_slot[miss_rows] = claimed
            slots[miss] = claimed
        return slots, miss

    def release(self, slots: np.ndarray) -> None:
        """Drop the pins ``reserve`` took for ``slots``."""
        self.slot_pins[slots] -= 1

    def rollback(self, rows: np.ndarray, slots: np.ndarray, miss: np.ndarray) -> None:
        """Undo a ``reserve`` whose misses were not filled (rows evicted for
        them stay evicted, as in Edge-LLM)."""
        miss_slots = slots[miss]
        self.row_slot[rows[miss]] = 0
        self.slot_row[miss_slots] = -1
        self.slot_ref[miss_slots] = False
        self.used -= miss_slots.size
        self.release(slots)

    def _claim(self, count: int) -> np.ndarray:
        usable = self.num_slots - 1
        claimed = []
        visited = 0
        while count:
            if visited >= 2 * usable:
                raise RuntimeError("PLE cache: CLOCK found no unpinned slot")
            window = min(usable, max(1024, 4 * count))
            index = (self.hand - 1 + np.arange(window)) % usable + 1
            unpinned = self.slot_pins[index] == 0
            referenced = self.slot_ref[index]
            take = np.flatnonzero(unpinned & ~referenced)[:count]
            # The hand stops right after the last slot it takes.
            stop = int(take[-1]) + 1 if take.size == count else window
            self.slot_ref[index[:stop][unpinned[:stop] & referenced[:stop]]] = False
            got = index[take]
            self.slot_pins[got] += 1
            self.slot_ref[got] = True
            claimed.append(got)
            count -= got.size
            visited += stop
            self.hand = int(index[stop - 1]) % usable + 1
        return np.concatenate(claimed).astype(np.int32)


class ReadPlan(NamedTuple):
    """Merged reads: ``file``, ``offset``, ``length``; ``position`` of each
    read in the concatenated read buffer; ``source`` of each span there."""

    file: np.ndarray
    offset: np.ndarray
    length: np.ndarray
    position: np.ndarray
    source: np.ndarray


def plan_reads(
    file: np.ndarray,
    offset: np.ndarray,
    length: int | np.ndarray,
    file_end: np.ndarray,
    page: int,
) -> ReadPlan:
    """Plan page-aligned reads for byte spans (Edge-LLM ``planPleReads``).

    Each span widens to whole pages (not past its file's end); the widened
    spans are sorted by (file, offset) and overlapping or adjacent ones are
    merged, so no page is read twice and no gap page is read.
    """
    length = np.broadcast_to(np.asarray(length, np.int64), offset.shape)
    order = np.lexsort((offset, file))
    span_file = file[order]
    span_offset = offset[order]
    start = span_offset - span_offset % page
    end = span_offset + length[order]
    end = np.minimum(end + (-end) % page, file_end[span_file])
    # Running end of the current read within a file: (file, end) as one key.
    key = span_file.astype(np.int64) << 44 | end
    running = np.maximum.accumulate(key)
    new = np.ones(order.size, bool)
    new[1:] = (span_file[1:] != span_file[:-1]) | (
        start[1:] > (running[:-1] & ((1 << 44) - 1))
    )
    first = np.flatnonzero(new)
    read_offset = start[first]
    read_end = np.maximum.reduceat(end, first) if first.size else end[:0]
    read_length = read_end - read_offset
    position = np.zeros(first.size, np.int64)
    np.cumsum(read_length[:-1], out=position[1:])
    read_id = np.cumsum(new) - 1
    source = np.empty(order.size, np.int64)
    source[order] = position[read_id] + span_offset - read_offset[read_id]
    return ReadPlan(span_file[first], read_offset, read_length, position, source)


class PreadReader:
    """Parallel ``pread`` of planned reads (Edge-LLM ``PleReadExecutor``)."""

    def __init__(self, fds: list[int], readers: int, fadvise_random: bool) -> None:
        if not 1 <= readers <= MAX_READERS:
            raise ValueError(f"{ENV_READERS} must be 1..{MAX_READERS}, got {readers}")
        self.fds = fds
        self.file_end = np.asarray([os.fstat(fd).st_size for fd in self.fds], np.int64)
        if fadvise_random:
            # Scattered rows: kernel readahead would only read unused pages.
            for fd in self.fds:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.readers = readers
        self.nowait = hasattr(os, "RWF_NOWAIT")
        self.pool = ThreadPoolExecutor(max_workers=readers, thread_name_prefix="ple_read")
        self.buffer = np.empty(0, np.uint8)
        self.read_calls = 0
        self.disk_reads = 0
        self.read_bytes = 0

    def read(self, plan: ReadPlan, items: list[tuple[int, int]], base: int) -> int:
        """Blocking reads of ``(read index, bytes already done)`` items."""
        view = memoryview(self.buffer)
        calls = 0
        for index, done in items:
            fd = self.fds[plan.file[index]]
            position = int(plan.position[index]) - base
            length = int(plan.length[index])
            offset = int(plan.offset[index])
            while done < length:
                count = os.preadv(
                    fd, [view[position + done : position + length]], offset + done
                )
                calls += 1
                if count <= 0:
                    raise OSError(f"PLE table file ended before byte {offset + length}")
                done += count
        return calls

    def _read_cached(
        self, plan: ReadPlan, first: int, last: int, base: int
    ) -> tuple[list[tuple[int, int]], int]:
        """Read what the page cache already holds, without blocking.

        ``RWF_NOWAIT`` returns at once (``EAGAIN``) when a read would wait for
        the disk; those reads, and the rest of short ones, go to the reader
        threads.  Rows in the page cache thus cost one syscall on this thread
        and no thread hand-off.
        """
        if not self.nowait:
            return [(index, 0) for index in range(first, last)], 0
        view = memoryview(self.buffer)
        pending = []
        calls = 0
        for index in range(first, last):
            position = int(plan.position[index]) - base
            length = int(plan.length[index])
            calls += 1
            try:
                count = os.preadv(
                    self.fds[plan.file[index]],
                    [view[position : position + length]],
                    int(plan.offset[index]),
                    os.RWF_NOWAIT,
                )
            except BlockingIOError:
                count = 0
            except OSError:  # RWF_NOWAIT unsupported here: always block
                self.nowait = False
                return [(i, 0) for i in range(index, last)], calls
            if count < length:
                pending.append((index, max(count, 0)))
        return pending, calls

    def read_waves(self, plan: ReadPlan):
        """Yield ``(base, end)`` per wave once its reads are in ``self.buffer``;
        bytes ``[base, end)`` of the concatenated read space are then at
        ``self.buffer[: end - base]``."""
        total = int(plan.length.sum())
        cuts = np.searchsorted(
            plan.position, np.arange(0, total, READ_WAVE_BYTES), side="left"
        ).tolist()
        cuts = sorted(set(cuts) | {plan.length.size})
        for first, last in zip(cuts[:-1], cuts[1:]):
            base = int(plan.position[first])
            end = int(plan.position[last - 1] + plan.length[last - 1])
            if self.buffer.size < end - base:
                self.buffer = np.empty(max(end - base, READ_WAVE_BYTES), np.uint8)
            pending, calls = self._read_cached(plan, first, last, base)
            self.read_calls += calls
            self.disk_reads += len(pending)
            if len(pending) <= 1:
                self.read_calls += self.read(plan, pending, base)
            else:
                # The reads that wait for the disk, spread over the readers.
                tasks = min(self.readers, len(pending))
                for calls in self.pool.map(
                    lambda part: self.read(plan, part, base),
                    [pending[i::tasks] for i in range(tasks)],
                ):
                    self.read_calls += calls
            self.read_bytes += end - base
            yield base, end


__all__ = [
    "ClockSlotCache",
    "PreadReader",
    "ReadPlan",
    "env_int",
    "plan_reads",
    "ple_cache_slots",
]
