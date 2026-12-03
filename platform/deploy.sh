#!/bin/bash
# Deploy Filter of the Day to the droplet:  platform/deploy.sh   (from the repo, on your Mac)
# Copies filters/ (the renderer), platform/ (the app) and filter_studio/ (served at /studio/),
# then runs deploy/remote.sh there.
set -euo pipefail
HOST=${HOST:-cs180}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
rsync -az --delete \
  --exclude '__pycache__' --exclude '.venv' --exclude 'data/' --exclude 'out/' --exclude 'models/' \
  --exclude 'tests/' --exclude '*.ipynb' --exclude '.pytest_cache' \
  "$ROOT/filters" "$ROOT/platform" "$ROOT/filter_studio" "$HOST:/opt/cs180-filters/"
ssh "$HOST" 'bash /opt/cs180-filters/platform/deploy/remote.sh'
echo "live: https://filters.142-93-20-186.sslip.io"
