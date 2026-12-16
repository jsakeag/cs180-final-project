-- Filter of the Day. SQLite, WAL mode. Every statement is idempotent: run at every start.

CREATE TABLE IF NOT EXISTS prompts (
    day   TEXT PRIMARY KEY,               -- 'YYYY-MM-DD', Pacific time
    text  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS invites (
    code       TEXT PRIMARY KEY,
    uses_left  INTEGER NOT NULL,
    note       TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS makers (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    token_hash  TEXT NOT NULL UNIQUE,     -- sha256 of the upload token; the token itself is never stored
    invite      TEXT NOT NULL DEFAULT '', -- unused since sign-up opened to everyone
    voter       TEXT,                     -- voter cookie of the browser that joined (no voting on own filters)
    created     TEXT NOT NULL,
    ip          TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS submissions (
    id         INTEGER PRIMARY KEY,
    maker      INTEGER NOT NULL REFERENCES makers(id),
    day        TEXT NOT NULL REFERENCES prompts(day),
    title      TEXT NOT NULL,
    parts      TEXT NOT NULL,             -- e.g. 'look,stack'
    uses_face  INTEGER NOT NULL,          -- 1: show on portraits in matchups
    status     TEXT NOT NULL DEFAULT 'ready',   -- ready | hidden
    rating     REAL NOT NULL DEFAULT 1500,
    games      INTEGER NOT NULL DEFAULT 0,
    wins       INTEGER NOT NULL DEFAULT 0,
    placed     INTEGER NOT NULL DEFAULT 0,
    above      INTEGER,                   -- placement bounds (see ranking.py)
    below      INTEGER,
    created    TEXT NOT NULL,
    ip         TEXT NOT NULL DEFAULT '',
    request    INTEGER,                   -- the filter request it answers (requests.id), or NULL
    dest       TEXT NOT NULL DEFAULT 'prompt'   -- where it was posted: prompt (today's prompt) | original | request
);
CREATE INDEX IF NOT EXISTS submissions_day ON submissions(day, status);

CREATE TABLE IF NOT EXISTS votes (
    id       INTEGER PRIMARY KEY,
    day      TEXT NOT NULL,
    voter    TEXT NOT NULL,
    ip       TEXT NOT NULL,
    a        INTEGER NOT NULL,
    b        INTEGER NOT NULL,
    winner   INTEGER,                     -- a, b, or NULL for a skip
    photo    TEXT NOT NULL,
    created  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS votes_voter ON votes(voter, day);
CREATE INDEX IF NOT EXISTS votes_time ON votes(created);

CREATE TABLE IF NOT EXISTS requests (        -- "make a filter that looks like ...", from the landing page
    id       INTEGER PRIMARY KEY,
    text     TEXT NOT NULL,
    name     TEXT NOT NULL DEFAULT '',        -- optional, as given
    voter    TEXT,                            -- the browser's voter cookie, if any
    ip       TEXT NOT NULL DEFAULT '',
    created  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS post_votes (      -- up / down votes on the feed (one per browser per filter)
    submission  INTEGER NOT NULL REFERENCES submissions(id),
    voter       TEXT NOT NULL,
    value       INTEGER NOT NULL,             -- 1 or -1
    ip          TEXT NOT NULL DEFAULT '',
    created     TEXT NOT NULL,
    PRIMARY KEY (submission, voter)
);
CREATE INDEX IF NOT EXISTS post_votes_time ON post_votes(created);

CREATE TABLE IF NOT EXISTS request_votes (   -- up / down votes on filter requests in the feed
    request     INTEGER NOT NULL REFERENCES requests(id),
    voter       TEXT NOT NULL,
    value       INTEGER NOT NULL,             -- 1 or -1
    ip          TEXT NOT NULL DEFAULT '',
    created     TEXT NOT NULL,
    PRIMARY KEY (request, voter)
);
