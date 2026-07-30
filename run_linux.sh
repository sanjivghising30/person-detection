#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  ./setup_linux.sh
fi

.venv/bin/python main.py
