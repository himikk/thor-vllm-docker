"""vllm_ple_mmap — serve the Qwen3.8-Flash-Next N-gram (PLE) table from NVMe via mmap.

Thor adaptation of blazux/qwen3.8-Flash-DGX/src/vllm_ple_mmap.py (Apache-2.0),
re-targeted at the ``qwen4_exp`` naming of vLLM main (28f6739576, engram era):

  * patched class is still ``Qwen4ExpNGramEmbedding`` (nvidia/ngram_embedding.py)
  * the inner storage class is now selected between
    ``Qwen4ExpPLEPinnedHostEmbedding`` (native engram cpu_offload, allocates the
    WHOLE table as one pinned buffer in __init__) and ``Qwen4ExpPLEDeviceEmbedding``
    (whole table as one CUDA buffer); we swap BOTH for a placeholder
  * the wrapper's forward signature is
    ``(hidden_states, input_ids, query_start_loc, ngram_context)`` and it calls
    ``self.ngram_embedding(ngram_ids).flatten(-2)``
  * the placeholder must expose: ``supports_prefetch = False`` (wrapper skips
    the async-prefetch paths), ``weight`` (wrapper logs dtype/device/is_pinned),
    ``dequantize(embeddings, output_dtype)`` (ple_layer._dequantize_embeddings
    calls it on the inner embedding; BF16 tables pass through unchanged)

Why: the Intel W4A16-AutoRound checkpoint ships ONE dense PLE table under
``layers.1.ple`` — 128 shards of [2500012 x 160] BF16 = ~96 GiB (16 ngram
heads x prime-sized ~20M rows above ngram_vocab_size_base=20M, ple_embed_dim
2560 = 16 x 160). A token only ever touches ~16 rows, so the table can live
on disk and be served through the page cache. The native engram path cannot
hold it: a 96 GiB contiguous pinned allocation does not fit in the 122 GB UMA
pool next to the model weights.

How: with VLLM_PLE_MMAP=1 this module patches ``Qwen4ExpNGramEmbedding``:
  * ``__init__`` swaps the inner embedding class for a tiny placeholder whose
    ``forward(ids)`` gathers rows from ``np.memmap`` views of the checkpoint's
    ``layers.1.ple...shard_*.safetensors`` shards (zero-copy, page-cache backed);
  * ``load_weights`` drops the shard tensors on the floor and opens the memmaps;
  * ``forward`` (hashing + lookup) is wrapped in a custom op
    ``vllm::ple_mmap_lookup`` so that (a) torch.compile treats it as opaque and
    (b) it can be listed in ``-cc.splitting_ops`` and run OUTSIDE piecewise CUDA
    graphs: the gather is CPU work + a pageable H2D copy, which cannot live inside
    a capture. Use ``-cc.cudagraph_mode=PIECEWISE`` (not FULL*) or ``--enforce-eager``.

Knobs (env):
  VLLM_PLE_MMAP=1            enable
  VLLM_PLE_MMAP_WORKERS=32   gather threads (page faults overlap across threads)
  VLLM_PLE_MMAP_CHUNK=2048   rows per gather task
  VLLM_PLE_MMAP_PREWARM=0    1 = stream the whole table once at load to fill the
                             page cache with whatever memory is free
"""

from __future__ import annotations

import glob
import inspect
import json
import logging
import mmap
import math
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("vllm.ple_mmap")

ENV_ENABLE = "VLLM_PLE_MMAP"
_FP8_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0").lower() in ("1", "true", "yes")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def parse_safetensors_header(path: str) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) of a safetensors file."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header, 8 + header_len


class MmapPleTable:
    """Row gather over a table split into ``split_ngram_parts`` shard files."""

    def __init__(
        self,
        shards: dict[int, tuple[str, int, int]],
        shard_size: int,
        row_bytes: int,
        torch_dtype: torch.dtype,
        workers: int = 32,
        chunk: int = 2048,
    ) -> None:
        if not shards:
            raise ValueError("no PLE shards")
        self.shard_size = int(shard_size)
        self.row_bytes = int(row_bytes)
        self.torch_dtype = torch_dtype
        self.chunk = max(1, int(chunk))
        self.paths: list[str | None] = [None] * (max(shards) + 1)
        self.mm: list[np.memmap | None] = [None] * (max(shards) + 1)
        self.rows_total = 0
        self.madvise_ok = 0
        for idx, (path, offset, rows) in shards.items():
            self.paths[idx] = path
            self.mm[idx] = np.memmap(
                path, dtype=np.uint8, mode="r", offset=offset, shape=(rows, row_bytes)
            )
            # Lookups are random 320-byte rows. Default readahead pulls ~128 KiB
            # per page fault and thrashes the page cache: measured 24 s per
            # 96k-row gather without this, 0.6 s with MADV_RANDOM.
            try:
                self.mm[idx]._mmap.madvise(mmap.MADV_RANDOM)
                self.madvise_ok += 1
            except (AttributeError, OSError):
                pass
            self.rows_total += rows
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))

    def gather(self, ids: np.ndarray) -> np.ndarray:
        """ids: int64 [N] global row ids -> uint8 [N, row_bytes] (a fresh array)."""
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return np.empty((0, self.row_bytes), dtype=np.uint8)
        uniq, inverse = np.unique(ids, return_inverse=True)
        if uniq[0] < 0 or uniq[-1] >= self.shard_size * len(self.mm):
            raise IndexError(
                f"PLE row id out of range: [{uniq[0]}, {uniq[-1]}] "
                f"for {self.rows_total} rows"
            )
        shard = uniq // self.shard_size
        local = uniq - shard * self.shard_size
        out = np.empty((uniq.size, self.row_bytes), dtype=np.uint8)

        bounds = np.flatnonzero(np.diff(shard)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [uniq.size]))
        tasks: list[tuple[int, int, int]] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            si = int(shard[s])
            for c in range(s, e, self.chunk):
                tasks.append((si, c, min(c + self.chunk, e)))

        def run(task: tuple[int, int, int]) -> None:
            si, a, b = task
            mm = self.mm[si]
            if mm is None:
                raise IndexError(f"PLE shard {si} missing")
            out[a:b] = mm[local[a:b]]

        if len(tasks) == 1:
            run(tasks[0])
        else:
            for _ in self.pool.map(run, tasks):
                pass
        return out[inverse]

    def prewarm(self) -> None:
        """Stream every shard once so the page cache holds as much as it can."""
        block = 64 << 20
        for path, mm in zip(self.paths, self.mm):
            if path is None or mm is None:
                continue
            start = mm.offset
            end = start + mm.shape[0] * mm.shape[1]
            with open(path, "rb", buffering=0) as f:
                pos = start
                while pos < end:
                    n = f.readinto(bytearray(min(block, end - pos)))  # noqa: F841
                    if not n:
                        break
                    pos += n


class _MmapNgramEmbedding(nn.Module):
    """Duck-types the bits of the PLE storage classes the wrapper code reads.

    ``weight`` is a zero-row stub: the wrapper logs ``weight.dtype`` /
    ``weight.device`` / ``weight.is_pinned()`` right after construction, and
    nothing else may read it (shard loads are dropped in ``load_weights``).
    ``supports_prefetch = False`` makes the wrapper skip the async-prefetch
    paths and run the synchronous hash+lookup instead.
    """

    supports_prefetch = False

    def __init__(
        self, num_embeddings: int, embedding_dim: int, params_dtype=None
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.org_vocab_size = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self._zeros_dtype = params_dtype or torch.bfloat16
        self.weight = torch.empty(0, dtype=self._zeros_dtype)
        self.table: MmapPleTable | None = None

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype):
        """ple_layer._dequantize_embeddings calls this on the inner embedding.

        FP8 tables (NVFP4 checkpoints): torch decodes e4m3/e5m2 natively in
        ``.to()``, then multiply by the single global checkpoint scale —
        same math as Qwen4ExpPLEFp8EmbeddingMethod.dequantize. BF16/F16
        tables are stored unquantized — pass through, only cast when the
        model dtype differs.
        """
        if embeddings.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            scale = getattr(self, "weight_scale", None)
            if scale is None:
                raise RuntimeError("PLE mmap: FP8 table is missing weight_scale")
            return embeddings.to(output_dtype) * scale.to(output_dtype)
        if embeddings.dtype == output_dtype:
            return embeddings
        return embeddings.to(output_dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        table = self.table
        if table is None:
            # Weights never loaded (e.g. --load-format dummy): keep the plumbing
            # alive with zeros so kernel tests can run without the 44 GiB table.
            return torch.zeros(
                (*ids.shape, self.embedding_dim),
                dtype=self._zeros_dtype,
                device=ids.device,
            )
        ids_np = ids.detach().to("cpu", non_blocking=False).numpy().reshape(-1)
        rows = table.gather(ids_np)  # uint8 [N, row_bytes], fresh & writable
        out = torch.from_numpy(rows).view(table.torch_dtype)
        out = out.to(ids.device, non_blocking=True)
        return out.reshape(*ids.shape, self.embedding_dim)


def _find_shards(
    model_path: str, layer_idx: int
) -> tuple[dict[int, tuple[str, int, int]], str | None, tuple[str, int, int] | None]:
    """Locate ``layers.<idx>.ple.ple_embedding.ngram_embedding.shard_N.weight``.

    Returns (shards, dtype_str, scale_entry) where scale_entry is
    (path, abs_offset, nbytes) of ``ngram_embedding.weight_scale`` or None.
    """
    shard_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
    )
    scale_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.weight_scale$"
    )
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted(
            {
                os.path.join(model_path, fn)
                for name, fn in weight_map.items()
                if shard_re.search(name) or scale_re.search(name)
            }
        )
    else:
        files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))

    shards: dict[int, tuple[str, int, int]] = {}
    dtype_str: str | None = None
    scale_entry: tuple[str, int, int] | None = None
    for path in files:
        header, data_start = parse_safetensors_header(path)
        for name, meta in header.items():
            m = shard_re.search(name)
            if m:
                start, end = meta["data_offsets"]
                rows, cols = meta["shape"]
                if dtype_str is None:
                    dtype_str = meta["dtype"]
                elif meta["dtype"] != dtype_str:
                    raise ValueError("PLE shards have mixed dtypes")
                if end - start != rows * cols * _itemsize(dtype_str):
                    raise ValueError(f"PLE shard {name}: size/shape mismatch")
                shards[int(m.group(1))] = (path, data_start + start, rows)
                shard_cols = cols
            elif scale_re.search(name):
                start, end = meta["data_offsets"]
                scale_entry = (path, data_start + start, end - start, meta["dtype"])  # type: ignore[assignment]
    if shards:
        # Return cols through dtype_str consumer; keep it simple: stash on dict.
        shards["__cols__"] = shard_cols  # type: ignore[index]
    return shards, dtype_str, scale_entry


def _itemsize(dtype_str: str) -> int:
    return {
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "U8": 1,
        "I8": 1,
        "BF16": 2,
        "F16": 2,
        "F32": 4,
    }[dtype_str]


def _read_scale(entry: tuple) -> torch.Tensor:
    path, offset, nbytes, dtype_str = entry
    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read(nbytes)
    if dtype_str == "F32":
        return torch.tensor(struct.unpack("<f", raw[:4])[0], dtype=torch.float32)
    if dtype_str == "BF16":
        u16 = struct.unpack("<H", raw[:2])[0]
        return torch.tensor(u16 << 16, dtype=torch.int32).view(torch.float32).squeeze()
    if dtype_str == "F16":
        return torch.frombuffer(bytearray(raw[:2]), dtype=torch.float16).clone().squeeze()
    raise ValueError(f"unsupported weight_scale dtype {dtype_str}")


_REGISTRY: dict[str, nn.Module] = {}
_OP_NAME = "ple_mmap_lookup"


def _lookup_impl(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    layer = _REGISTRY[layer_name]
    result = layer._ple_mmap_orig_forward(
        hidden_states, input_ids, query_start_loc, ngram_context
    )
    output[: result.shape[0]].copy_(result.to(output.dtype))


def _lookup_fake(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return


def _register_op() -> None:
    if hasattr(torch.ops.vllm, _OP_NAME):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    op_func = _lookup_impl
    # vLLM main (94e pin): qwen4_exp runs with compilation mode NONE and the
    # new breakable cudagraph — piecewise capture no longer splits at
    # torch.compile splitting_ops; ops must opt in via eager_break_during_
    # capture so host-side work (our D2H mmap gather) runs between graph
    # segments instead of under active stream capture (CUDA forbids
    # unpinned CPU copies during capture). No-op without an active capture,
    # and absent on older pins (the fork split via torch.compile and the op
    # already ran outside the compiled pieces).
    try:
        from vllm.compilation.breakable_cudagraph import (
            eager_break_during_capture,
        )

        op_func = eager_break_during_capture(_lookup_impl)
    except ImportError:
        pass

    direct_register_custom_op(
        op_name=_OP_NAME,
        op_func=op_func,
        mutates_args=["output"],
        fake_impl=_lookup_fake,
    )


def apply(cls: type) -> None:
    """Patch ``Qwen4ExpNGramEmbedding`` (pass the class) when enabled."""
    if not enabled():
        return
    if getattr(cls, "_ple_mmap_patched", False):
        return
    mod = sys.modules[cls.__module__]
    orig_init = cls.__init__
    orig_load_weights = cls.load_weights
    orig_forward = cls.forward
    _init_sig = inspect.signature(orig_init)

    def __init__(self, *args, **kwargs):
        # Bind against the live signature: the branch force-pushes regularly
        # and has already gained a `layer_name` parameter; binding instead of
        # naming parameters keeps this wrapper valid across those rebases.
        bound = _init_sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        # Run the stock constructor (hash buffers, workspaces, ...) with the
        # inner embedding class swapped for our placeholder so nothing large
        # is allocated. quant_config=None keeps the stock code from selecting
        # an FP8 quant method that would create an FP8 weight parameter.
        bound.arguments["quant_config"] = None
        # The storage class moved across force-pushes: this pin selects between
        # Qwen4ExpPLEPinnedHostEmbedding (native engram cpu_offload) and
        # Qwen4ExpPLEDeviceEmbedding via engram_config at runtime — swap BOTH
        # names the module holds; the placeholder ignores extra kwargs
        # (padding_size/prefix/embedding_method/num_ngram_heads/...).
        emb_attrs = [
            a
            for a in (
                "Qwen4ExpPLEPinnedHostEmbedding",
                "Qwen4ExpPLEDeviceEmbedding",
                "PLEVocabParallelEmbedding",
                "VocabParallelEmbedding",
            )
            if hasattr(mod, a)
        ]
        if not emb_attrs:
            raise RuntimeError(
                "PLE mmap: no embedding class found in ngram_embedding module"
            )
        real_classes = [(a, getattr(mod, a)) for a in emb_attrs]
        factory = (
            lambda n, d, **_kw: _MmapNgramEmbedding(
                n, d, params_dtype=_kw.get("params_dtype")
            )
        )
        try:
            for a in emb_attrs:
                setattr(mod, a, factory)
            orig_init(*bound.args, **bound.kwargs)
        finally:
            for a, real in real_classes:
                setattr(mod, a, real)
        prefix = bound.arguments.get("prefix")
        params_dtype = bound.arguments.get("params_dtype")
        if prefix is None:
            raise RuntimeError("PLE mmap: cannot determine layer prefix")
        self._ple_mmap_prefix = prefix
        _REGISTRY[prefix] = self
        self._ple_mmap_model_path = None
        try:
            from vllm.config import get_current_vllm_config
            self._ple_mmap_model_path = get_current_vllm_config().model_config.model
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("PLE mmap: cannot read model path from vllm config: %s", exc)
        if params_dtype is not None:
            self.ngram_embedding._zeros_dtype = params_dtype
        logger.info(
            "PLE mmap: %s -> placeholder embedding (%d rows x %d), table will be mmapped",
            prefix, self.ngram_embedding.org_vocab_size, self.head_dim,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        rest: list[tuple[str, torch.Tensor]] = []
        for name, w in weights:
            if name.startswith("ngram_embedding.shard_") and name.endswith(".weight"):
                loaded.add(name)  # served from disk, never materialised
                continue
            if name == "ngram_embedding.weight_scale":
                # Plain attribute on the placeholder: Qwen4ExpPLELayer reads it
                # through _get_embedding_weight_scale() during dequant.
                self.ngram_embedding.weight_scale = (
                    w.detach().to(device=torch.accelerator.current_accelerator())
                )
                loaded.add(name)
                continue
            rest.append((name, w))
        loaded.update(orig_load_weights(self, rest))
        _setup_table(self)
        return loaded

    def _setup_table(self) -> None:
        if self.ngram_embedding.table is not None:
            return
        model_path = self._ple_mmap_model_path
        if not model_path or not os.path.isdir(model_path):
            raise RuntimeError(
                f"PLE mmap: model path {model_path!r} is not a local directory; "
                "point --model at the downloaded snapshot"
            )
        m = re.search(r"layers\.(\d+)\.", self._ple_mmap_prefix)
        if not m:
            raise RuntimeError(f"PLE mmap: cannot find layer index in {self._ple_mmap_prefix!r}")
        layer_idx = int(m.group(1))
        shards, dtype_str, scale_entry = _find_shards(model_path, layer_idx)
        if not shards:
            raise RuntimeError(f"PLE mmap: no shard tensors for layer {layer_idx} under {model_path}")
        cols = shards.pop("__cols__")  # type: ignore[arg-type]
        if cols != self.head_dim:
            raise RuntimeError(f"PLE mmap: shard width {cols} != head_dim {self.head_dim}")
        torch_dtype = None
        if dtype_str in _FP8_DTYPES:
            torch_dtype = _FP8_DTYPES[dtype_str]
            if not hasattr(self.ngram_embedding, "weight_scale"):
                if scale_entry is None:
                    raise RuntimeError("PLE mmap: FP8 shards without ngram_embedding.weight_scale")
                self.ngram_embedding.weight_scale = (
                    _read_scale(scale_entry).to(torch.accelerator.current_accelerator())
                )
        elif dtype_str in ("BF16", "F16"):
            torch_dtype = {"BF16": torch.bfloat16, "F16": torch.float16}[dtype_str]
            # _dequantize_embeddings passes non-FP8 tensors through unchanged,
            # so a plain BF16/FP16 table needs no scale.
        else:
            raise RuntimeError(f"PLE mmap: unsupported shard dtype {dtype_str}")
        # Derive the shard layout from what is actually on disk instead of
        # config.split_ngram_parts: the checkpoint's shard count is the source
        # of truth and configs across checkpoints have carried stale defaults.
        parts = len(shards)
        vocab = int(self.ngram_embedding.org_vocab_size)
        shard_size = math.ceil(vocab / parts)
        for idx, (_p, _o, rows) in shards.items():
            expected = max(0, min(shard_size, vocab - idx * shard_size))
            if rows != expected:
                raise RuntimeError(
                    f"PLE mmap: shard {idx} has {rows} rows, expected {expected}"
                )
        # cols is in elements; rows on disk are cols * itemsize bytes
        # (FP8=1 B/elem, BF16/F16=2 B/elem).
        itemsize = torch.empty((), dtype=torch_dtype).element_size()
        row_bytes = cols * itemsize
        table = MmapPleTable(
            shards, shard_size, row_bytes, torch_dtype,
            workers=_env_int("VLLM_PLE_MMAP_WORKERS", 32),
            chunk=_env_int("VLLM_PLE_MMAP_CHUNK", 2048),
        )
        if _env_int("VLLM_PLE_MMAP_PREWARM", 0):
            logger.info(
                "PLE mmap: prewarming page cache (%.1f GiB)...",
                table.rows_total * row_bytes / 2**30,
            )
            table.prewarm()
        self.ngram_embedding.table = table
        logger.info(
            "PLE mmap: layer %d, %d shards, %d rows x %d B (%.1f GiB on disk), dtype %s, %d workers, readahead off on %d/%d shards",
            layer_idx, len(shards), table.rows_total, row_bytes,
            table.rows_total * row_bytes / 2**30, dtype_str, table.pool._max_workers,
            table.madvise_ok, len(shards),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        *args,
        **kwargs,
    ):
        num_tokens = input_ids.reshape(-1).shape[0]
        table = self.ngram_embedding.table
        dtype = table.torch_dtype if table is not None else self.ngram_embedding._zeros_dtype
        output = torch.empty(
            (num_tokens, self.embedding_dim), dtype=dtype, device=input_ids.device
        )
        getattr(torch.ops.vllm, _OP_NAME)(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
            output,
            self._ple_mmap_prefix,
        )
        return output

    _register_op()
    cls._ple_mmap_orig_forward = orig_forward
    cls.forward = forward
    cls.__init__ = __init__
    cls.load_weights = load_weights
    cls._setup_table = _setup_table
    cls._ple_mmap_patched = True
    logger.info("PLE mmap patch applied to %s.%s", cls.__module__, cls.__name__)
