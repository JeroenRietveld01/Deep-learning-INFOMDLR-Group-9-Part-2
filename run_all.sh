#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -r requirements.txt

python -m src.train --model tcn --lookback 20 --epochs 300
python -m src.tune --model tcn --trials 20
python -m src.recursive_predict --checkpoint models/best_tcn.pt --steps 200

if [[ -f "Xtest.mat" ]]; then
  python -m src.evaluate --checkpoint models/best_tcn.pt --xtest Xtest.mat
else
  echo "Xtest.mat not found; skipping final evaluation."
fi
