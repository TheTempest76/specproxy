"""The live race: lane configs keep secrets out and stay read-only; ledger events become page events."""
import yaml

from specproxy.race import Race, lane_config


def _raw(tmp_path):
    p = tmp_path / "specproxy.yaml"
    p.write_text(yaml.safe_dump({
        "mode": "off",
        "upstreams": [{"name": "github", "command": "docker",
                       "args": ["run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "ghcr.io/github/github-mcp-server"],
                       "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}"}}],
        "sie": {"api_key": "${SIE_API_KEY}"}}))
    return p


def test_lane_configs_keep_placeholders_and_force_read_only(tmp_path):
    out = tmp_path / "on.yaml"
    lane_config(_raw(tmp_path), "on", ["/data/sessions/*.jsonl"], out)
    text = out.read_text()
    cfg = yaml.safe_load(text)
    assert "${GITHUB_TOKEN}" in text and "${SIE_API_KEY}" in text   # interpolated by the child, never written
    assert cfg["mode"] == "on" and cfg["predictor"]["train_ledgers"] == ["/data/sessions/*.jsonl"]
    assert cfg["predictor"]["learn_from_use"] is False              # a race must not learn from earlier races
    args = cfg["upstreams"][0]["args"]
    assert args[-3:] == ["-e", "GITHUB_READ_ONLY=1", "ghcr.io/github/github-mcp-server"]
    lane_config(_raw(tmp_path), "off", ["/x"], out)
    assert yaml.safe_load(out.read_text())["predictor"]["train_ledgers"] == []


def test_ledger_events_become_page_events():
    got = []
    race = Race(None, [], None, lambda kind, **f: got.append((kind, f)))
    started = {}
    t0 = 100.0
    events = [
        {"event": "request_received", "wall": 101.0, "call_id": 1, "tool": "list_issues", "args": {"repo": "r"}},
        {"event": "response_sent", "wall": 101.5, "call_id": 1},
        {"event": "spec_launch", "wall": 101.6, "tool": "issue_read", "args": {"n": 1}, "args_hash": "h", "session": "s"},
        {"event": "spec_hit", "wall": 102.0, "tool": "issue_read", "saved": 0.9, "result": "secret text"},
        {"event": "upstream_end", "wall": 102.1, "call_id": 2},
    ]
    hits = sum(race._show("on", e, t0, started) for e in events)
    assert hits == 1
    kinds = [k for k, _ in got]
    assert kinds == ["call_start", "call_end", "spec_launch", "spec_hit"]
    assert got[1][1]["waited"] == 0.5 and got[0][1]["t"] == 1.0
    assert "result" not in got[3][1] and "session" not in got[2][1]
    got.clear()
    assert race._show("off", events[2], t0, started) == 0 and not got   # the off lane never speculates
