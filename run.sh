#!/usr/bin/env bash
# Usage: ./run.sh /path/to/model.gguf [quartz_server.py options]
#        QZ_MODEL=/path/to/model.gguf ./run.sh [quartz_server.py options]
# QZ_TP selects the build (2 by default, 3 for tp3, 4 for tp4).
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -gt 0 ]]; then
    model=$1
    shift
else
    model=${QZ_MODEL:-}
fi
if [[ -z $model ]]; then
    echo "Usage: $0 /path/to/model.gguf [server options] (or set QZ_MODEL)" >&2
    exit 2
fi
[[ -r $model ]] || { echo "Cannot read model: $model" >&2; exit 1; }

# Use an explicit interpreter, or create and maintain a repository-local venv.
if [[ -n ${PYTHON:-} ]]; then
    python=$PYTHON
elif [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
else
    python3 -m venv .venv
    python=.venv/bin/python
fi
if ! "$python" -c 'import jinja2' 2>/dev/null; then
    if [[ -n ${PYTHON:-} ]]; then
        echo 'Set PYTHON to a Python 3 interpreter with Jinja2 installed.' >&2
        exit 1
    fi
    "$python" -m pip install jinja2
fi

case ${QZ_TP:-2} in
    2) make -s -j1 ;;
    3) make -s -j1 tp3 ;;
    4) make -s -j1 tp4 ;;
    *) echo "QZ_TP must be 2, 3 or 4 (got ${QZ_TP:-2})" >&2; exit 2 ;;
esac

exec "$python" quartz/server/quartz_server.py --model "$model" "$@"
