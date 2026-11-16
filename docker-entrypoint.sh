#!/usr/bin/env bash
# Container entrypoint: apply mods (eugr-style --apply-mod), then exec vllm.
# Mods are directories mounted at /opt/mods/<name> by run-recipe.py; the mod
# list arrives via VLLM_APPLY_MODS (space-separated). Each mod's run.sh gets
# the phase "container-init" and may patch the installed vLLM in place
# (idempotent, reverse-checked). If VLLM_APPLY_MODS is empty this reduces to
# plain `vllm "$@"`.
set -euo pipefail

for mod in ${VLLM_APPLY_MODS:-}; do
    script="/opt/mods/$mod/run.sh"
    if [ -f "$script" ]; then
        echo "[entrypoint] applying mod: $mod"
        bash "$script" container-init
    else
        echo "[entrypoint] mod '$mod': no run.sh, skipping"
    fi
done

exec vllm "$@"
