#!/usr/bin/env bash
# macOS / Linux setup. Needs Java 17 or 21 and Python 3.10+.
#   macOS:  brew install openjdk@17 python@3.12
#   Ubuntu: sudo apt install openjdk-17-jdk python3.12-venv
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ -z "${JAVA_HOME:-}" ] && [ -x /usr/libexec/java_home ]; then
  echo "Tip: export JAVA_HOME=\$(/usr/libexec/java_home -v 17)"
fi
echo "Done. Activate with: source .venv/bin/activate"
echo "Smoke test:          python -m agentfail demo --skip-perf"
