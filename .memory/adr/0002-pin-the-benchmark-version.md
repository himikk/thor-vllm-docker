# ADR-0002: Tool Eval numbers carry their benchmark version and `--parallel 1`

**Status:** Accepted
**Date:** 2026-12-11

## Context

On 2026-12-11 a reported "accuracy regression from 93.3 to 88" was traced to the benchmark
itself: the historic numbers were taken with `uvx git+...` (v3.1.0, released 19 Nov), while
later runs used a locally installed 2.0.3 from May. The same server and image scored **85 on
2.0.3 and 94 on v3.1.0**. The historic runs also used the default `--parallel 1`.

## Decision

A Tool Eval number may be recorded only together with the pinned tool tag, and any comparison
with historical numbers uses `--parallel 1`:

```bash
uvx --from git+https://github.com/SeraphimSerapis/tool-eval-bench.git@v3.1.0 \
  tool-eval-bench … --parallel 1
```

## Considered alternatives

- **Use whatever `tool-eval-bench` is on PATH** — rejected: it silently pins May's 2.0.3.
- **Compare across versions with a correction factor** — rejected: the scoring changed, there is
  no stable offset.

## Consequences

- (+) Numbers are comparable across months and agents.
- (−) Every run needs network access for `uvx`; a cached run is acceptable only if the version is
  printed alongside the result.
- Check: every recorded score names `v3.1.0` (or the version it used) and the parallelism.
