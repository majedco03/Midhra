#!/usr/bin/env bash
# The commands shown in docs/demo.gif. record.sh runs this inside a copy of
# sample/ under asciinema; you can also run it by hand in any Midhra repo.

type_cmd() {
  printf '\033[1;32m$\033[0m '
  local s=$1 i
  for ((i = 0; i < ${#s}; i++)); do printf '%s' "${s:i:1}"; sleep 0.03; done
  echo
  sleep 0.4
}

run() { type_cmd "$1"; eval "$1"; sleep 1.5; }

clear
run "python -m pytest -q"
run "midhra run --yes"
run "python -m pytest -q"
run "git diff --stat"
sleep 2
