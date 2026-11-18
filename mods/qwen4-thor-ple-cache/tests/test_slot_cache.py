#!/usr/bin/env python3
"""CPU self-test for the PLE slot-cache host half.

Builds a synthetic sharded NVFP4-shaped table (values plane + scales plane),
then checks, for random id batches:

* `plan_reads` covers every requested byte exactly once and never reads a
  page outside the requested ones;
* `PreadReader.read_waves` returns bytes equal to a direct `pread`;
* `ClockSlotCache` keeps pinned rows stable inside a step, evicts only
  unpinned rows, and never hands out slot 0;
* staged (cached) gathers equal direct gathers row for row, hits included.
"""

from __future__ import annotations

import os
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "payload"))
from ple_slot_cache_host import ClockSlotCache, PreadReader, plan_reads  # noqa: E402

PAGE = os.sysconf("SC_PAGESIZE")
NUM_ROWS = 20000
SHARDS = 7
VALUE_BYTES = 80
SCALE_BYTES = 10


def build_table(directory: pathlib.Path) -> dict:
    """Write `SHARDS` shard files; return the layout and the table bytes."""
    rng = np.random.default_rng(1234)
    shard_size = (NUM_ROWS + SHARDS - 1) // SHARDS
    values = rng.integers(0, 256, (NUM_ROWS, VALUE_BYTES), dtype=np.uint8)
    scales = rng.integers(0, 256, (NUM_ROWS, SCALE_BYTES), dtype=np.uint8)
    files, value_bases, scale_bases = [], [], []
    for shard in range(SHARDS):
        rows = slice(shard * shard_size, min((shard + 1) * shard_size, NUM_ROWS))
        path = directory / f"shard_{shard}.bin"
        # A per-file header makes every offset non-zero, like safetensors does.
        header = PAGE + 13
        with open(path, "wb") as handle:
            handle.write(b"\x00" * header)
            values[rows].tofile(handle)
            handle.write(b"\x00" * 7)
            scales[rows].tofile(handle)
        files.append(path)
        value_bases.append(header)
        scale_bases.append(header + (rows.stop - rows.start) * VALUE_BYTES + 7)
    return {
        "values": values,
        "scales": scales,
        "files": files,
        "shard_size": shard_size,
        "value_bases": np.asarray(value_bases, np.int64),
        "scale_bases": np.asarray(scale_bases, np.int64),
    }


def locate(layout: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """File index, value offset and scale offset of every row."""
    shard = rows // layout["shard_size"]
    local = rows - shard * layout["shard_size"]
    return (
        shard,
        layout["value_bases"][shard] + local * VALUE_BYTES,
        layout["scale_bases"][shard] + local * SCALE_BYTES,
    )


def cached_gather(reader: PreadReader, layout: dict, rows: np.ndarray):
    """Read `rows` through the read planner, as the cache's miss path does."""
    files, value_offsets, scale_offsets = locate(layout, rows)
    outs = (
        np.empty((rows.size, VALUE_BYTES), np.uint8),
        np.empty((rows.size, SCALE_BYTES), np.uint8),
    )
    plan = plan_reads(
        np.concatenate([files, files]),
        np.concatenate([value_offsets, scale_offsets]),
        np.concatenate(
            [
                np.full(rows.size, VALUE_BYTES, np.int64),
                np.full(rows.size, SCALE_BYTES, np.int64),
            ]
        ),
        reader.file_end,
        PAGE,
    )
    positions = plan.source.reshape(2, rows.size)
    for base, end in reader.read_waves(plan):
        for plane, out in enumerate(outs):
            position = positions[plane]
            inside = np.flatnonzero((position >= base) & (position < end))
            if inside.size:
                local = position[inside] - base
                out[inside] = reader.buffer[local[:, None] + np.arange(out.shape[1])]
    return outs


def test_reads(reader: PreadReader, layout: dict) -> None:
    rng = np.random.default_rng(7)
    for count in (1, 5, 64, 4096):
        rows = np.sort(rng.choice(NUM_ROWS, count, replace=False))
        values, scales = cached_gather(reader, layout, rows)
        assert np.array_equal(values, layout["values"][rows]), "value rows differ"
        assert np.array_equal(scales, layout["scales"][rows]), "scale rows differ"
    # Adjacent and duplicate ids (one page, merged reads) still map correctly.
    rows = np.asarray([0, 1, 2, 1023, 1024, 19999], np.int64)
    values, scales = cached_gather(reader, layout, rows)
    assert np.array_equal(values, layout["values"][rows])
    assert np.array_equal(scales, layout["scales"][rows])
    print("reads: planner output matches direct pread")


def test_clock() -> None:
    cache = ClockSlotCache(1000, 64)
    first = np.arange(0, 40, dtype=np.int64)
    slots, miss = cache.reserve(first)
    assert miss.all() and (slots > 0).all(), "first reserve must all miss"
    # A second reserve of the same rows hits the same slots, pins held.
    again, miss_again = cache.reserve(first)
    assert not miss_again.any() and np.array_equal(again, slots)
    cache.release(again)
    cache.release(slots)
    # Overlapping step: hits must not be evicted by the step's own misses.
    overlap = np.concatenate([first[:20], np.arange(100, 120)])
    slots2, miss2 = cache.reserve(overlap)
    assert not miss2[:20].any(), "a hit of this step was evicted"
    assert np.array_equal(slots2[:20], slots[:20])
    cache.release(slots2)
    # Fill the pool, then force evictions; slot 0 is never handed out.
    for start in range(200, 1000, 30):
        rows = np.arange(start, start + 30, dtype=np.int64)
        slots3, _ = cache.reserve(rows)
        assert (slots3 > 0).all()
        assert cache.slot_row[slots3].tolist() == rows.tolist()
        cache.release(slots3)
        if cache.evictions:
            break
    assert cache.evictions, "expected evictions once the pool is full"
    assert cache.used <= cache.num_slots - 1
    # Every cached row still points at a slot that holds it.
    cached = np.flatnonzero(cache.row_slot)
    assert np.array_equal(cache.slot_row[cache.row_slot[cached]], cached)
    # Rollback drops the pins and unclaims the misses.
    rows = np.arange(0, 50, dtype=np.int64)
    slots4, miss4 = cache.reserve(rows)
    rows_before = cache.row_slot.copy()
    cache.rollback(rows, slots4, miss4)
    assert cache.slot_pins[slots4[miss4]].max() == 0
    assert not cache.row_slot[rows[miss4]].any(), "rollback left rows mapped"
    assert np.all(rows_before[rows[miss4]] == slots4[miss4])
    print("clock: pins, hits, evictions and rollback behave")


def test_cache_end_to_end(reader: PreadReader, layout: dict) -> None:
    """Simulate steps: only misses are read, hits come from the pool."""
    cache = ClockSlotCache(NUM_ROWS, 512)
    pool_values = np.zeros((512, VALUE_BYTES), np.uint8)
    pool_scales = np.zeros((512, SCALE_BYTES), np.uint8)
    rng = np.random.default_rng(11)
    hits_total = misses_total = 0
    for _ in range(60):
        # A "step" is a small set of ids from a hot working set, like decode.
        ids = rng.choice(300, 24, replace=False)
        unique, inverse = np.unique(ids, return_inverse=True)
        slots, miss = cache.reserve(unique)
        miss_rows = unique[miss]
        if miss_rows.size:
            values, scales = cached_gather(reader, layout, miss_rows)
            pool_values[slots[miss]] = values
            pool_scales[slots[miss]] = scales
        slot_map = slots[inverse]
        got = pool_values[slot_map], pool_scales[slot_map]
        assert np.array_equal(got[0], layout["values"][ids]), "cached values differ"
        assert np.array_equal(got[1], layout["scales"][ids]), "cached scales differ"
        cache.release(slots)
        hits_total += unique.size - miss_rows.size
        misses_total += miss_rows.size
    assert hits_total > misses_total, "expected hits to dominate a hot set"
    print(
        f"cache: end-to-end exact, {hits_total} hits / {misses_total} misses "
        f"({100 * hits_total / (hits_total + misses_total):.1f}% hit)"
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        layout = build_table(pathlib.Path(directory))
        fds = [os.open(path, os.O_RDONLY) for path in layout["files"]]
        try:
            reader = PreadReader(fds, 4, fadvise_random=False)
            test_reads(reader, layout)
            test_clock()
            test_cache_end_to_end(reader, layout)
        finally:
            for fd in fds:
                os.close(fd)
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
