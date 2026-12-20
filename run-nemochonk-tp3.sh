#!/usr/bin/env bash
# Three-MI50 NemoChonk preset. The model path is required.
# Usage: ./run-nemochonk-tp3.sh /path/to/model.gguf [quartz_server.py options]
# Network, credentials and Brave search remain explicit; see README.md.
set -euo pipefail
cd "$(dirname "$0")"

export QZ_TP=3
export QZ_LINK=${QZ_LINK:-host}
export QZ_LOAD_THREADS=${QZ_LOAD_THREADS:-4}
export QZ_NC_SAMPLING=${QZ_NC_SAMPLING:-1}
export QZ_NC_NATIVE_TURNS=${QZ_NC_NATIVE_TURNS:-1}
export QZ_MODEL_ID=${QZ_MODEL_ID:-nemochonk-nano}
export QZ_IMG_CACHE=${QZ_IMG_CACHE:-8}
export QZ_START_TIMEOUT=${QZ_START_TIMEOUT:-3600}

if [[ ${QZ_NC_BASELINE:-0} == 1 ]]; then
    export QZ_SCHED_BATCH=${QZ_SCHED_BATCH:-0} QZ_NC_BATCH=${QZ_NC_BATCH:-1}
    export QZ_NC_CACHE_MIB=${QZ_NC_CACHE_MIB:-0} QZ_PROMPT_REUSE=${QZ_PROMPT_REUSE:-0}
    export QZ_NC_MTP=${QZ_NC_MTP:-0} QZ_NC_FAST_DECODE=${QZ_NC_FAST_DECODE:-0}
    export QZ_NC_PACKED=${QZ_NC_PACKED:-0} QZ_NC_ROUTER_F32=${QZ_NC_ROUTER_F32:-1}
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 /path/to/model.gguf [quartz_server.py options]" >&2
    exit 2
fi
model=$1
shift

# Put preset defaults before user options so an explicit server option wins.
exec ./run.sh "$model" \
    --max-ctx "${QZ_MAX_CTX:-1048576}" --mmproj "${QZ_MMPROJ:-auto}" \
    --progress "${QZ_PROGRESS:-10}" "$@"
