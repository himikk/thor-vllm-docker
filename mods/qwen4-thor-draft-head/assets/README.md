# draft_vocab_code_47232.npy

Reduced draft vocabulary (`QWEN4EXP_DRAFT_VOCAB`) for the MTP drafter: 47232 int32
token ids (multiple of 128) ranked by corpus frequency, after byte/special/added
tokens. Only affects draft acceptance/speed, never output.

Rebuild + verify (asset: 189056 bytes, sha256 4b2ff616…c139, built 2026-11-18):

    docker run --rm --entrypoint python3 --user 1000:1000 \
      -e HOME=/work-out -e HF_HOME=/work-out/hf \
      -v /tmp/opencode:/work:ro -v /tmp/opencode/draft-vocab-work:/work-out \
      -v /home/himik/.cache/huggingface:/hf:ro -v /usr/lib/python3.12:/host-py312:ro \
      -v /home/himik/code/thor-vllm-docker:/repo \
      vllm-thor:latest /work/NemoClaw-Thor/serving/docker/patches/qwen4exp-draft-head/build_draft_vocab.py \
      /hf/linked/fn-fp4-local /repo/mods/qwen4-thor-draft-head/assets/draft_vocab_code_47232.npy \
      --size 47232 --corpus /work/vllm033/vllm /host-py312 /repo /work/NemoClaw-Thor/serving

Corpus (59.92 M chars): vLLM sources, host Python 3.12 stdlib (mounted at
`/host-py312`), this repo, NemoClaw serving. `--verify` with the same corpus:
47232 unique ids, range 0..248076 (tokenizer vocab 248077), all byte/special
ids kept, `def`/` return`/` self`/`import`/`\n`/`<think>`/`<tool_call>` kept,
corpus coverage 100.0000% — valid.
