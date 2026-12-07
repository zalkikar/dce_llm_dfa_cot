#!/usr/bin/env bash

set -euo pipefail

GPU="${1:?gpu index (2-5) or none}"; shift
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:25.06-py3-onset-moc-tfmain}"
ENTRY_ARGS=()
if [ "${VLLM:-0}" = "1" ]; then
  IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:latest}"
  ENTRY_ARGS=(--entrypoint "")
fi
REPO_DIR="${REPO_DIR:-/s/larkspur/b/$USER/dce_llm_dfa_cot}"
HF_CACHE="${HF_CACHE:-/s/larkspur/b/$USER/hf_cache}"
USER_SITE_ARGS=(-e PYTHONUSERBASE="/s/larkspur/b/$USER/pyuser/$(echo "$IMAGE" | tr '/:' '__')")
if [ "${SHARED_USER_SITE:-0}" = "1" ]; then USER_SITE_ARGS=(); fi

GPU_ARGS=()
if [ "$GPU" != "none" ]; then GPU_ARGS=(--gpus "device=$GPU"); fi
mkdir -p "$HF_CACHE"

docker run --rm -i "${GPU_ARGS[@]}" "${ENTRY_ARGS[@]}" \
  --user "$(id -u):$(id -g)" \
  --shm-size=1g --ulimit memlock=-1 --ulimit stack=67108864 \
  --network="host" \
  -v /home/$USER:/home/$USER \
  -v /s/larkspur/b/$USER:/s/larkspur/b/$USER \
  -e HF_HOME="$HF_CACHE" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -e HOME="/home/$USER" \
  "${USER_SITE_ARGS[@]}" \
  -e USER="$USER" \
  -e TORCHINDUCTOR_CACHE_DIR="/s/larkspur/b/$USER/torch_cache" \
  -w "$REPO_DIR" \
  "$IMAGE" \
  bash -c 'pip install --user -q scikit-learn matplotlib >/dev/null 2>&1; exec "$@"' _ "$@"