#!/usr/bin/env python3
"""run-recipe.py — launch a serving profile from a declarative YAML recipe.

The recipe is the single source of truth for a profile. The runner:
  1. checks the image exists (missing -> hint ./build.sh, like eugr's
     check_image_exists; builds are never implicit),
  2. runs the recipe's host `prep:` steps (weight download/assembly etc.),
  3. mounts each entry of `mods:` at /opt/mods/<name>:ro and passes the mod
     list via VLLM_APPLY_MODS so docker-entrypoint.sh applies them
     (container-init) before `exec vllm serve`,
  4. resolves the HF snapshot and assembles the docker run command
     (Thor-specific constants live here, not in every recipe).

Usage:
  ./run-recipe.py recipes/qwen38next-w4a16.yaml          # launch
  ./run-recipe.py qwen38next-w4a16 --dry-run             # print command only
"""
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
import urllib.request

try:
    import yaml
except ImportError:
    print("ERROR: pyyaml required (pip install pyyaml)", file=sys.stderr)
    sys.exit(2)

REPO = pathlib.Path(__file__).resolve().parent
# The n-gram PLE gather is a CPU op + H2D copy and MUST stay outside captured
# CUDA graphs; these splitting ops are what makes PIECEWISE work on this stack.
SPLITTING_OPS = [
    "vllm::unified_attention_with_output", "vllm::unified_mla_attention_with_output",
    "vllm::mamba_mixer2", "vllm::mamba_mixer", "vllm::short_conv",
    "vllm::qwen4_exp_ple_short_conv", "vllm::qwen4_exp_qsa_with_output",
    "vllm::linear_attention", "vllm::qwen_gdn_attention_core",
    "vllm::qwen_gdn_attention_core_fused_norm_packed", "vllm::sparse_attn_indexer",
    "vllm::ple_mmap_lookup",
]


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def resolve_recipe(arg: str) -> pathlib.Path:
    p = pathlib.Path(arg)
    if p.suffix == ".yaml" and p.exists():
        return p
    cand = REPO / "recipes" / f"{arg}.yaml"
    if cand.exists():
        return cand
    die(f"recipe not found: {arg}")


def image_exists(image: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", image],
                          capture_output=True).returncode == 0


def resolve_snapshot(hf_cache: pathlib.Path, model: str, rev: str) -> pathlib.Path:
    repo_dir = hf_cache / "hub" / f"models--{model.replace('/', '--')}"
    if not repo_dir.exists():
        die(f"model cache missing: {repo_dir}\n"
            f"  1. download the weights (see the recipe's prep: steps)\n"
            f"  2. or use --dry-run to inspect the command")
    if rev:
        snap = repo_dir / "snapshots" / rev
        if not (snap / "config.json").exists():
            die(f"snapshot '{rev}' has no config.json under {repo_dir}")
        return snap
    for s in sorted((repo_dir / "snapshots").glob("*/")):
        if (s / "config.json").exists():
            return s
    die(f"no snapshot with config.json under {repo_dir}")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    dry = "--dry-run" in sys.argv
    arg = next(a for a in sys.argv[1:] if not a.startswith("--"))
    r = yaml.safe_load(resolve_recipe(arg).read_text())

    model = r["model"]
    image = r.get("image", "vllm-thor:latest")
    container = r.get("container", "vllm-thor")
    served_name = r.get("served_model_name", model.split("/")[-1].lower())
    mods = list(r.get("mods") or [])
    hf_cache = pathlib.Path(os.environ.get(
        "HF_CACHE", r.get("hf_cache", pathlib.Path.home() / ".cache/huggingface")))

    if not image_exists(image):
        die(f"image '{image}' not built.\n"
            f"  1. build it:  ./build.sh --rebuild-vllm\n"
            f"  2. then rerun this recipe")

    for cmd in r.get("prep", []) or []:
        print(f">> prep: {cmd}")
        if not dry and subprocess.run(cmd, shell=True, cwd=REPO).returncode != 0:
            die(f"prep step failed: {cmd}")

    model_path = r.get("model_path")
    if model_path:
        snap = pathlib.Path(os.path.expanduser(str(model_path)))
        if not snap.is_absolute():
            snap = hf_cache / snap
        if not (snap / "config.json").exists():
            die(f"model_path has no config.json: {snap}")
    else:
        snap = resolve_snapshot(hf_cache, model, r.get("snapshot_rev", ""))
    try:
        snap_in_container = pathlib.Path("/hf") / snap.relative_to(hf_cache)
    except ValueError:
        snap_in_container = snap
    port = int(r.get("port", 8001))
    bind = r.get("bind", "127.0.0.1")
    ctx = int(r.get("ctx", 262144))
    seqs = int(r.get("seqs", 8))
    gpu_mem = float(r.get("gpu_mem", 0.75))
    mtp = int(r.get("mtp", 0))
    chunked = int(r.get("chunked_tokens", 8192))
    runner = r.get("runner", "generate")
    if runner not in ("generate", "pooling"):
        die(f"unknown runner: {runner}")

    for m in mods:
        if not (REPO / "mods" / m).exists():
            die(f"mod not found: mods/{m}")
    # PLE tables: native disk_offload (#59958) keeps them in the checkpoint
    # files; pass --engram-config '{"disk_offload": true}' via extra_args.
    # VLLM_PLE_MMAP=1 in the recipe env selects our NVMe-mmap patcher instead
    # (fallback, and the only path that needs the ple_mmap_lookup split op).
    env = {
        "HF_HOME": "/hf", "HF_HUB_OFFLINE": "1",
    }
    if mods:
        env["VLLM_APPLY_MODS"] = " ".join(mods)
    env.update({str(k): str(v) for k, v in (r.get("env") or {}).items()})
    if env.get("VLLM_PLE_MMAP") == "1":
        splitting_ops = SPLITTING_OPS
    else:
        splitting_ops = [op for op in SPLITTING_OPS if op != "vllm::ple_mmap_lookup"]

    argv = ["docker", "run", "-d", "--name", container, "--gpus", "all",
            "--ipc=host", "--shm-size=16g", "-p", f"{bind}:{port}:8000",
            "-v", f"{hf_cache}:/hf"]
    for m in mods:
        argv += ["-v", f"{REPO / 'mods' / m}:/opt/mods/{m}:ro"]
    argv += [x for kv in env.items() for x in ("-e", f"{kv[0]}={kv[1]}")]
    argv += ["--entrypoint", "/opt/docker-entrypoint.sh", image,
             "serve", str(snap_in_container),
             "--served-model-name", served_name,
             "--host", "0.0.0.0", "--port", "8000",
             "--load-format", r.get("load_format", "safetensors"),
             "--max-model-len", str(ctx), "--max-num-seqs", str(seqs),
             "--gpu-memory-utilization", str(gpu_mem),
             "--max-num-batched-tokens", str(chunked),
             "--no-enable-flashinfer-autotune"]

    if runner == "pooling":
        # Embedding/rerank server: chat parsers, chunked prefill and
        # cudagraph splitting ops do not apply to the pooling runner.
        argv += ["--runner", "pooling"]
    else:
        argv += ["--enable-chunked-prefill",
                 "--enable-auto-tool-choice",
                 "--tool-call-parser", r.get("tool_parser", "qwen3_xml"),
                 "--reasoning-parser", r.get("reasoning_parser", "qwen3")]

        if r.get("prefix_cache", False):
            argv.append("--enable-prefix-caching")
        else:
            argv.append("--no-enable-prefix-caching")

        cg = r.get("cudagraph", "piecewise")
        if cg == "eager":
            argv.append("--enforce-eager")
        elif cg == "piecewise":
            argv += ["-cc.cudagraph_mode=PIECEWISE",
                     f"-cc.splitting_ops={json.dumps(splitting_ops)}"]
        elif cg != "full":
            die(f"unknown cudagraph mode: {cg}")

    spec = r.get("spec_config")
    if spec:
        argv.append("--speculative-config")
        argv.append(json.dumps(spec))
    elif mtp:
        argv.append("--speculative-config")
        argv.append(json.dumps({"method": "mtp", "num_speculative_tokens": mtp}))
    if r.get("ple_disabled"):
        argv += ["--hf-overrides", json.dumps({"text_config": {"ple_layer_ids": []}})]
    argv += [a for extra in (r.get("extra_args") or []) for a in shlex.split(str(extra))]

    if dry:
        print(" ".join(shlex.quote(str(a)) for a in argv))
        return 0

    subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    print(f">> {container}: {model} @{snap.name} on {bind}:{port}, mods: {mods or '-'}")
    subprocess.run(argv, check=True)
    print(f">> watch:  docker logs -f {container}")

    if not (r.get("verify") and mods) or "--no-verify" in sys.argv:
        return 0

    deadline = time.monotonic() + int(r.get("verify_timeout", 900))
    print(f">> waiting for http://{bind}:{port}/health (up to "
          f"{int(r.get('verify_timeout', 900))}s) ...")
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://{bind}:{port}/health", timeout=5):
                print(">> server is up")
                break
        except Exception:
            time.sleep(10)
    else:
        print(f">> WARNING: server not healthy in time, skipping verify; "
              f"check: docker logs {container}")
        return 0
    rc = subprocess.run(["bash", f"mods/{mods[0]}/run.sh", "verify",
                         f"http://{bind}:{port}"], cwd=REPO).returncode
    print(f">> verify {'OK' if rc == 0 else 'FAILED'} (exit {rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
