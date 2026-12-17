#!/usr/bin/env bash
# Records docs/demo.gif: a real `midhra run` on the small shop project in sample/.
#
# Needs midhra, pytest and asciinema on PATH and a model key (e.g. OPENROUTER_API_KEY)
# in the environment. agg (https://github.com/asciinema/agg) turns the recording
# into a GIF. Usage: docs/demo/record.sh [work-dir]
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=${1:-$(mktemp -d)}/shop
rm -rf "$work" && mkdir -p "$work"
cp -R "$here/sample/." "$work"
cd "$work"

# Keep the recording clean: no pager waiting for a key, no model-loading noise.
export GIT_PAGER=cat HF_HUB_VERBOSITY=error TRANSFORMERS_VERBOSITY=error

git init -q && git add -A && git -c user.name=demo -c user.email=demo@example.com commit -qm "Sample shop"
midhra init --provider openrouter --test-cmd "python -m pytest -q" --yes > /dev/null
git add -A && git -c user.name=demo -c user.email=demo@example.com commit -qm "Set up midhra"

asciinema rec --overwrite --cols 100 --rows 34 -c "bash '$here/demo.sh'" "$here/demo.cast"

if command -v agg > /dev/null; then
  agg --idle-time-limit 2 --last-frame-duration 4 --font-size 16 --theme monokai "$here/demo.cast" "$here/../demo.gif"
fi
echo "Recorded $here/demo.cast"
