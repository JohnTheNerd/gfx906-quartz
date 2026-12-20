#!/usr/bin/env bash
# Set QZ_API_KEY_FILE before exposing port 5001 to untrusted clients.
set -euo pipefail
cd "$(dirname "$0")"
name=NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
model=${1:-"$HOME/models/$name"}
if [[ $# == 0 && ! -r "$model" ]]; then
    model=/mnt/models/gguf/$name
    export QZ_START_TIMEOUT=${QZ_START_TIMEOUT:-3600}
fi
[[ -r "$model" ]] || { echo "Cannot read model: $model" >&2; exit 1; }
python=${PYTHON:-python3}
if ! "$python" -c 'import jinja2' 2>/dev/null; then
    if [[ -z ${PYTHON:-} && -x ../project-maya/.venv/bin/python ]]; then
        python=../project-maya/.venv/bin/python
    else
        echo 'Set PYTHON to a Python 3 interpreter with Jinja2 installed.' >&2
        exit 1
    fi
fi
# Keep compilation serial on the 8 GiB container.
make -s -j1 tp3
export QZ_MODEL_ID=${QZ_MODEL_ID:-nemochonk-nano}
export QZ_LINK=${QZ_LINK:-host} QZ_LOAD_THREADS=${QZ_LOAD_THREADS:-4}
export QZ_NC_SAMPLING=${QZ_NC_SAMPLING:-1}
export QZ_NC_NATIVE_TURNS=${QZ_NC_NATIVE_TURNS:-1}
# Opt-in diagnostic path. Keep the same model, router precision and chat
# template. Override one switch at a time to narrow down a regression.
if [[ ${QZ_NC_BASELINE:-0} == 1 ]]; then
    export QZ_SCHED_BATCH=${QZ_SCHED_BATCH:-0} QZ_NC_BATCH=${QZ_NC_BATCH:-1}
    export QZ_NC_CACHE_MIB=${QZ_NC_CACHE_MIB:-0} QZ_PROMPT_REUSE=${QZ_PROMPT_REUSE:-0}
    export QZ_NC_MTP=${QZ_NC_MTP:-0} QZ_NC_FAST_DECODE=${QZ_NC_FAST_DECODE:-0}
    export QZ_NC_PACKED=${QZ_NC_PACKED:-0} QZ_NC_ROUTER_F32=${QZ_NC_ROUTER_F32:-1}
    echo "NemoChonk baseline | scheduler batch $QZ_SCHED_BATCH | cache $QZ_NC_CACHE_MIB MiB | prompt reuse $QZ_PROMPT_REUSE | MTP $QZ_NC_MTP | fast decode $QZ_NC_FAST_DECODE | packed $QZ_NC_PACKED" >&2
fi
# Auto-enable Brave when a key file is available. QZ_WEB_SEARCH=0 opts out.
brave_key_file=${QZ_BRAVE_API_KEY_FILE:-"$HOME/.config/quartz/brave.key"}
if [[ -f "$brave_key_file" && -r "$brave_key_file" && -s "$brave_key_file" ]]; then
    export QZ_BRAVE_API_KEY_FILE="$brave_key_file" QZ_WEB_SEARCH=${QZ_WEB_SEARCH:-1}
fi
# Prefer the matching Pixtral GGUF next to the model. A standalone path
# overrides discovery, and QZ_MMPROJ=0 keeps the server text-only.
export QZ_IMG_CACHE=${QZ_IMG_CACHE:-8}
exec "$python" quartz/server/quartz_server.py --model "$model" --tp 3 --progress "${QZ_PROGRESS:-10}" \
    --mmproj "${QZ_MMPROJ:-auto}" \
    --max-ctx "${QZ_MAX_CTX:-1048576}" --host 0.0.0.0 --port 5001
