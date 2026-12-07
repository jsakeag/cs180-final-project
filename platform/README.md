# Filter of the Day (platform)

The website for the daily filter challenge: a prompt each day, filters made with `filters/` and uploaded with
`filters/submit.py`, drawn live in the browser on the viewer's webcam or photo, and 1v1 voting (Elo with Beli-style placement).
Design and decisions: [PLAN.md](PLAN.md).

Live: https://filters.142-93-20-186.sslip.io

## Develop

```bash
cd platform
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest httpx
.venv/bin/python -m app.admin prompt add $(date +%F) "Golden hour"     # data goes to platform/data/
.venv/bin/uvicorn app.main:app --reload                                # http://127.0.0.1:8000
.venv/bin/pytest tests
```

Submit to your local server: `cd ../filters && python3 submit.py --server http://127.0.0.1:8000 --token ...`
(the editor shows your upload token after your first post).

## Deploy

`platform/deploy.sh` (from your Mac; uses `ssh cs180`). It copies `filters/` and `platform/` to
`/opt/cs180-filters`, then `deploy/remote.sh` installs or updates everything there: a `filters` system user, a
venv, the `filters` systemd service (uvicorn on 127.0.0.1:8100), a nightly backup cron, and, once, the Caddy site
block. It is safe to run again; it never touches the mock-beli app.

## Run it (on the droplet)

```bash
ssh cs180
cd /opt/cs180-filters/platform
A="sudo -u filters env $(cat /etc/filters.env | xargs) ../venv/bin/python -m app.admin"
$A prompt queue prompts.txt          # fill the next empty days, one line each
$A prompt list
$A makers
$A hide 12                           # take a submission down
$A requests                          # filter requests from the feed's "Submit a request"
journalctl -u filters -f             # logs
```

Data: `/var/lib/filters` (SQLite + each filter's bundle). Backups: `/var/backups/filters` (14 days).
