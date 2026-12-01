#!/bin/bash
# Runs on the droplet as root (deploy.sh calls it after rsync). Idempotent: safe to run on every deploy.
# Touches only Filter of the Day's own user, files, service and Caddy block.
set -euo pipefail
APP=/opt/cs180-filters
cd "$APP"

if ! dpkg -s python3-venv >/dev/null 2>&1; then
  apt-get install -y -q python3-venv >/dev/null 2>&1 || { apt-get update -q >/dev/null && apt-get install -y -q python3-venv >/dev/null; }
fi
chown -R root:root "$APP"
id filters >/dev/null 2>&1 || useradd --system --home /var/lib/filters --shell /usr/sbin/nologin filters
install -d -o filters -g filters -m 755 /var/lib/filters /var/lib/filters/subs
install -d -o filters -g filters -m 750 /var/backups/filters

if [ ! -f /etc/filters.env ]; then
  ( umask 077
  cat > /etc/filters.env <<ENV
FILTERS_DATA=/var/lib/filters
FILTERS_CODE=$APP/filters
FILTERS_SECRET=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
FILTERS_SECURE=1
ENV
  )
fi

[ -d venv ] || python3 -m venv venv
venv/bin/pip install -q --upgrade pip >/dev/null
venv/bin/pip install -q -r platform/requirements.txt
chmod -R go+rX "$APP"                      # the service runs as 'filters' and must read the code and venv

install -m 644 platform/deploy/filters.service /etc/systemd/system/filters.service
cat > /etc/cron.d/filters-backup <<CRON
15 3 * * * filters $APP/venv/bin/python $APP/platform/deploy/backup.py
CRON
systemctl daemon-reload
systemctl enable -q filters
systemctl restart filters

# Caddy: add our site block once, validate, then reload (never restart: mock-beli keeps serving).
if ! grep -q 'filters.142-93-20-186.sslip.io' /etc/caddy/Caddyfile; then
  cp /etc/caddy/Caddyfile /etc/caddy/Caddyfile.bak-$(date +%Y%m%d-%H%M%S)
  { cat /etc/caddy/Caddyfile; echo; cat platform/deploy/Caddyfile.filters; } > /tmp/Caddyfile.new
  caddy validate --config /tmp/Caddyfile.new --adapter caddyfile >/dev/null
  install -m 644 /tmp/Caddyfile.new /etc/caddy/Caddyfile
  systemctl reload caddy
fi

for i in $(seq 1 20); do
  if curl -sf http://127.0.0.1:8100/healthz >/dev/null; then echo "filters: up"; exit 0; fi
  sleep 1
done
echo "filters: health check failed" >&2
journalctl -u filters -n 30 --no-pager >&2
exit 1
