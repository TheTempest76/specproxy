from __future__ import annotations

import asyncio

import pytest

from specproxy.config import Config, EligibilityConfig, PredictorConfig
from specproxy.ledger import Ledger
from specproxy.predictor import Call, NGramPredictor
from specproxy.replay import RecordedCall, ngram_replay, sessions_from_events

from conftest import events, fake_upstream, running_proxy


def C(tool, **args):
    return Call(tool, args)


def test_ngram_predicts_most_frequent_follower():
    p = NGramPredictor(2)
    p.train([[C("list"), C("get", id=1)], [C("list"), C("get", id=1)], [C("list"), C("get", id=2)]])
    top = p.predict([C("list")], 2)
    assert [c.call.args for c in top] == [{"id": 1}, {"id": 2}]
    assert top[0].score == pytest.approx(2 / 3)


def test_ngram_backs_off_and_handles_empty():
    p = NGramPredictor(3)
    assert p.predict([C("x")], 2) == []
    p.train([[C("a"), C("b")]])
    assert p.predict([C("zzz")], 1)[0].call.tool in ("a", "b")  # unseen context -> global frequency


def rc(tool, gap, dur, eligible=True, **args):
    return RecordedCall(tool, args, gap, dur, eligible)


def test_replay_scores_exact_args_only_and_caps_savings():
    # every session: list then get(id=1). Held-out is predicted from the other two.
    s = lambda: [rc("list", None, 1.0), rc("get", 0.5, 2.0, id=1)]
    r = ngram_replay([s(), s(), s()], k=1)
    assert (r.calls, r.hits) == (3, 3)
    assert r.saved == pytest.approx(3 * 0.5)          # min(gap=0.5, duration=2.0) each
    assert r.oracle_captured == pytest.approx(1.0)
    # same tool, different args -> no hit (exact match, no fuzzy)
    mixed = [[rc("list", None, 1), rc("get", 1, 1, id=i)] for i in (1, 2, 3)]
    assert ngram_replay(mixed, k=1).hits == 0


def test_replay_never_counts_ineligible_tools():
    s = lambda: [rc("get", None, 1), rc("update", 1.0, 1.0, eligible=False)]
    r = ngram_replay([s(), s(), s()], k=2)
    assert r.hits == 0 and r.eligible_calls == 0 and r.oracle == 0
    only_writes = lambda: [rc("update", None, 1, eligible=False), rc("update", 1.0, 1.0, eligible=False)]
    assert ngram_replay([only_writes(), only_writes()], k=2).launched == 0


def test_replay_cannot_use_a_result_that_has_not_arrived():
    def session(parallel):
        a = RecordedCall("list", {}, None, 2.0, True, start=0.0)
        return [a, RecordedCall("get", {"id": 1}, 0.5, 1.0, True, start=1.0 if parallel else 2.5)]
    assert ngram_replay([session(False)] * 3, k=1).hits == 3
    assert ngram_replay([session(True)] * 3, k=1).hits == 0   # asked while `list` was still running


def test_replay_expires_old_results_and_counts_the_waste():
    s = lambda: [RecordedCall("list", {}, None, 1.0, True, start=0.0),
                 RecordedCall("get", {"id": 1}, 60.0, 1.0, True, start=61.0)]
    r = ngram_replay([s(), s()], k=1)
    assert r.hits == 0 and r.wasted >= 2


async def test_shadow_mode_logs_predictions_and_never_serves(tmp_path):
    train = tmp_path / "train.jsonl"
    led = Ledger(train)
    for sid in ("a", "b"):
        led.log("session_start", sid)
        led.log("request_received", sid, call_id=1, tool="list_items", args={}, think_gap=None)
        led.log("upstream_end", sid, call_id=1, duration=0.5)
        led.log("request_received", sid, call_id=2, tool="get_item", args={"id": "item-1"}, think_gap=1.0)
        led.log("upstream_end", sid, call_id=2, duration=0.5)
    led.close()
    cfg = Config(mode="shadow", eligibility=EligibilityConfig(blocklist_patterns=["delete"]),
                 predictor=PredictorConfig(train_ledgers=[str(train)]),
                 upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)  # the agent's think gap: prediction runs in the background meanwhile
        await client.call_tool("get_item", {"id": "item-1"})   # predicted -> would_hit
        await asyncio.sleep(0.3)
        await client.call_tool("get_item", {"id": "item-4"})   # not predicted -> would_miss
    names = [e["event"] for e in events(ledger)]
    assert "would_hit" in names and "would_miss" in names
    assert not [e for e in events(ledger) if e["event"] in ("spec_hit", "spec_launch")]
    pred = events(ledger, "prediction")[0]
    assert pred["candidates"][0]["tool"] == "get_item" and pred["candidates"][0]["eligible"] is True
    assert events(ledger, "session_start")[0]["eligible"]["get_item"] is True


async def test_shadow_blocks_ineligible_prediction(tmp_path):
    train = tmp_path / "train.jsonl"
    led = Ledger(train)
    for sid in ("a", "b"):
        led.log("request_received", sid, call_id=1, tool="get_item", args={"id": "item-1"}, think_gap=None)
        led.log("request_received", sid, call_id=2, tool="delete_everything", args={}, think_gap=1.0)
    led.close()
    cfg = Config(mode="shadow", predictor=PredictorConfig(train_ledgers=[str(train)]),
                 upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await client.call_tool("search", {"q": "x"})  # context unseen -> falls back to global frequency
        await asyncio.sleep(0.3)
    blocked = events(ledger, "spec_blocked")
    assert blocked and all("blocklist" in b["reason"] or "readOnly" in b["reason"] for b in blocked)
    assert all(c["eligible"] is False for p in events(ledger, "prediction") for c in p["candidates"]
               if c["tool"] == "delete_everything")


# -- record_results ----------------------------------------------------------------
async def test_results_recorded_redacted_truncated_and_replayable(tmp_path):
    from specproxy.config import RecordingConfig
    from specproxy.replay import sessions_from_events
    from specproxy.ledger import read_ledger
    cfg = Config(recording=RecordingConfig(record_results=True, max_result_chars=40),
                 upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await client.call_tool("list_items", {})
        await client.call_tool("search", {"q": "ghp_abcdefghijklmnopqrstuvwxyz0123"})
    ends = events(ledger, "upstream_end")
    assert ends[0]["result"].startswith('["item-1"') and ends[0]["result_truncated"] is True
    assert len(ends[0]["result"]) == 40
    assert "ghp_" not in ends[1]["result"] and "[REDACTED]" in ends[1]["result"]  # token in a URL
    calls = sessions_from_events(read_ledger(ledger))[0]
    assert calls[0].result == ends[0]["result"]


async def test_results_not_recorded_by_default(tmp_path):
    async with running_proxy(tmp_path) as (client, _, ledger):
        await client.call_tool("list_items", {})
    assert "result" not in events(ledger, "upstream_end")[0]


# -- result-aware predictor ----------------------------------------------------------
from specproxy.predictor import ResultAwarePredictor, extract_values, find_sources  # noqa: E402
from specproxy.replay import result_replay  # noqa: E402
from specproxy.sie_client import SIEClient  # noqa: E402


def issues_json(*nums):
    return "[" + ", ".join(f'{{"number": {n}, "html_url": "https://github.com/o/r/issues/{n}"}}' for n in nums) + "]"


def test_sources_and_extraction_work_on_truncated_json():
    r = issues_json(12, 11, 10)[:-30]  # truncated mid-object, like a capped ledger result
    assert find_sources(r, 12) == {"json:number"}
    assert find_sources(r, "12") == {"json:number"}          # string arg, numeric field
    assert extract_values(r, "json:number") == [12, 11, 10]
    assert extract_values(r, "url")[0] == "https://github.com/o/r/issues/12"


def triage_session(nums):
    lst = Call("list_issues", {"owner": "o", "repo": "r"}, issues_json(*nums))
    return [lst] + [Call("get_issue", {"owner": "o", "repo": "r", "issue_number": n}, "{}") for n in nums[:2]]


def test_result_aware_fills_args_from_last_result():
    p = ResultAwarePredictor()
    p.train([triage_session([5, 4]), triage_session([9, 8])])
    hist = [Call("list_issues", {"owner": "x", "repo": "y"}, issues_json(77, 76, 75))]
    top = p.predict(hist, 2)
    assert [c.call.args for c in top] == [{"owner": "x", "repo": "y", "issue_number": 77},
                                         {"owner": "x", "repo": "y", "issue_number": 76}]


def test_result_aware_beats_ngram_on_replay():
    sessions = [[RecordedCall(c.tool, c.args, 1.0, 1.0, True, c.result) for c in triage_session(n)]
                for n in ([5, 4], [9, 8], [3, 2], [7, 6])]
    assert ngram_replay(sessions, k=2).hits == 0       # never seen these issue numbers
    # list -> both get_issue calls run early; the second waits in the cache
    assert result_replay(sessions, k=2).hits == 2 * len(sessions)


class FlipSIE(SIEClient):
    name = "flip"

    def classify_read_only(self, tool, args):
        return True

    def rerank(self, query, docs):
        return list(range(len(docs)))  # prefers the last doc


class DeadSIE(FlipSIE):
    def rerank(self, query, docs):
        return None


def test_sie_rerank_reorders_and_no_opinion_keeps_order():
    hist = [Call("list_issues", {"owner": "x", "repo": "y"}, issues_json(77, 76, 75))]
    base = ResultAwarePredictor(sie=DeadSIE())
    flip = ResultAwarePredictor(sie=FlipSIE())
    for p in (base, flip):
        p.train([triage_session([5, 4]), triage_session([9, 8])])
    assert base.predict(hist, 1)[0].call.args["issue_number"] == 77
    assert flip.predict(hist, 1)[0].call.args["issue_number"] != 77


class FakeEntities:
    """Stands in for GLiNER on SIE: returns fixed spans per label and records what it was asked."""
    name = "fake"

    def __init__(self, spans):
        self.spans, self.asked = spans, []

    def extract_entities(self, text, labels):
        self.asked.append(labels)
        return {lb: self.spans.get(lb, []) for lb in labels}


def _prose_sessions():
    from specproxy.predictor import Call
    readme = "uv is fast. See docs/install.md for setup and the uv guide."
    return [[Call("list_issues", {"owner": "astral-sh", "repo": "uv"}, '{"issues": []}'),
             Call("get_readme", {"owner": "astral-sh", "repo": "uv"}, readme),
             Call("get_file_contents", {"owner": "astral-sh", "repo": "uv", "path": "docs/install.md"}, "...")]]


def test_prose_argument_learnt_as_entity_and_filled_by_gliner():
    from specproxy.predictor import Call, ResultAwarePredictor
    ents = FakeEntities({"file path": ["docs/migration.md", "docs/faq.md"]})
    p = ResultAwarePredictor(entities=ents)
    p.train(_prose_sessions())
    # repo=uv also appears in the README text, but it was already used: only path is learnt from prose
    assert p._sources[("get_readme", "get_file_contents", "path")] == {("get_readme", "entity:file path"): 1}
    assert ("get_readme", "get_file_contents", "repo") not in p._sources
    history = [Call("list_issues", {"owner": "astral-sh", "repo": "uv"}, "{}"),
               Call("get_readme", {"owner": "astral-sh", "repo": "uv"}, "Read docs/migration.md first.")]
    top = p.predict(history, k=2)
    assert [c.call.args["path"] for c in top] == ["docs/migration.md", "docs/faq.md"]
    assert top[0].call.args["repo"] == "uv" and ents.asked == [["file path"]]


def test_prose_source_ignored_without_gliner():
    from specproxy.predictor import Call, ResultAwarePredictor
    p = ResultAwarePredictor()
    p.train(_prose_sessions())
    history = [Call("get_readme", {"owner": "astral-sh", "repo": "uv"}, "Read docs/migration.md first.")]
    assert all(c.call.args.get("path") != "docs/migration.md" for c in p.predict(history, k=3))


def test_entities_by_label_orders_filters_and_dedupes():
    from specproxy.sie_client import entities_by_label
    res = [{"entities": [{"text": "b.md", "label": "file path", "score": 0.9, "start": 20},
                         {"text": "a.md", "label": "file path", "score": 0.95, "start": 5},
                         {"text": "x.md", "label": "file path", "score": 0.2, "start": 9}]},
           {"entities": [{"text": "a.md", "label": "file path", "score": 0.9, "start": 0},
                         {"text": "ruff", "label": "package name", "score": 0.9, "start": 3}]}]
    assert entities_by_label(res, ["file path"], 0.5) == {"file path": ["a.md", "b.md"]}


def test_superlinked_entities_no_opinion_when_cold_and_windows_text():
    from specproxy.config import SIEConfig
    from specproxy.sie_client import SuperlinkedSIEClient, text_windows
    sie = SuperlinkedSIEClient(SIEConfig(api_key="k"))
    assert sie.extract_entities("see docs/a.md", ["file path"]) is None   # cold: never waits
    words = " ".join(f"w{i}" for i in range(2000))
    wins = text_windows(words, size=1200, limit=8)
    assert len(wins) == 8 and all(len(w) <= 1200 for w in wins) and "".join(wins) == words[:sum(map(len, wins))]


def test_calls_made_at_once_count_once_as_waiting():
    from specproxy.replay import time_covered
    assert time_covered([(0, 2), (0.1, 3), (5, 6)]) == pytest.approx(4)   # one slow miss hides a fast hit
    assert time_covered([(5, 6), (0, 4), (1, 2)]) == pytest.approx(5)


def test_calibration_learns_that_late_list_items_are_rarely_opened():
    """The agent always opens the first two of five: guesses for items 3-5 score low, out of sample."""
    p = ResultAwarePredictor()
    p.train([triage_session(list(range(n, n + 5))) for n in range(10, 90, 10)])
    hist = [Call("list_issues", {"owner": "x", "repo": "y"}, issues_json(101, 102, 103, 104, 105))]
    scores = {c.call.args["issue_number"]: c.score for c in p.predict(hist, 5)}
    assert scores[101] > 0.8 and scores[102] > 0.8
    assert all(scores.get(n, 0) < 0.35 for n in (103, 104, 105))


def test_calibration_scores_memorised_ngram_guesses_low():
    """The n-gram only repeats calls it has seen: on a new repo that's never what comes next."""
    p = ResultAwarePredictor()
    p.train([triage_session([n, n + 1]) for n in range(10, 90, 10)])
    hist = [Call("list_issues", {"owner": "x", "repo": "y"}, "no numbers here")]
    assert all(c.score < 0.35 for c in p.predict(hist, 4))


def _past_use(folder, name="ledger-20260101-000000.jsonl"):
    """A ledger the proxy wrote on an earlier run: list_items, then get_item item-1, twice."""
    led = Ledger(folder / name)
    for sid in ("a", "b"):
        led.log("session_start", sid)
        led.log("request_received", sid, call_id=1, tool="list_items", args={}, think_gap=None)
        led.log("upstream_end", sid, call_id=1, duration=0.5, result="item-1 item-2")
        led.log("request_received", sid, call_id=2, tool="get_item", args={"id": "item-1"}, think_gap=1.0)
        led.log("upstream_end", sid, call_id=2, duration=0.5, result="one")
    led.close()


async def test_learns_from_its_own_past_ledgers(tmp_path):
    """No train_ledgers at all: the proxy still guesses, from the ledgers it wrote before."""
    own = tmp_path / "own"
    _past_use(own)
    cfg = Config(mode="shadow", ledger_dir=str(own), eligibility=EligibilityConfig(blocklist_patterns=["delete"]),
                 upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await asyncio.sleep(0.5)  # background training on past use
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)
        await client.call_tool("get_item", {"id": "item-1"})
    assert events(ledger, "predictor_trained")[0]["own"] == 2
    assert "would_hit" in [e["event"] for e in events(ledger)]


async def test_learn_from_use_off_means_no_guesses(tmp_path):
    own = tmp_path / "own"
    _past_use(own)
    cfg = Config(mode="shadow", ledger_dir=str(own), predictor=PredictorConfig(learn_from_use=False),
                 eligibility=EligibilityConfig(blocklist_patterns=["delete"]),
                 upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await asyncio.sleep(0.5)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)
        await client.call_tool("get_item", {"id": "item-1"})
    assert not events(ledger, "predictor_trained") and not events(ledger, "would_hit")


def test_held_out_replay_scores_only_the_test_sessions():
    to_rc = lambda s: [RecordedCall(c.tool, c.args, 1.0, 1.0, True, c.result) for c in s]
    train = [to_rc(triage_session(n)) for n in ([5, 4], [9, 8], [3, 2])]
    test = [to_rc(triage_session([70, 71]))]
    r = result_replay(test, k=2, train_only=train)
    assert r.calls == 2 and r.hits == 2          # one test session: both opens guessed from the list
    assert result_replay(test, k=2).hits == 0    # alone, there is nothing to learn from


def test_pull_requests_named_in_release_notes_are_learnt():
    """Release notes name pull requests in prose ("#123"), not in a JSON field."""
    from specproxy.predictor import extract_values, find_sources
    notes = '{"body": "Fixes #71 by @x in https://github.com/o/r/pull/70, colour &#39;"}'
    assert find_sources(notes, 71) == {"ref"} and extract_values(notes, "ref") == [71, 70]
    p = ResultAwarePredictor(2)
    s = lambda repo, *n: [Call("latest", {"repo": repo}, f'{{"body": "Fix #{n[0]}, add #{n[1]}"}}'),
                          Call("read_pr", {"repo": repo, "n": n[0]}, "{}")]
    p.train([s("a", 5, 6), s("b", 7, 8), s("c", 9, 10)])
    assert p.predict(s("d", 91, 92)[:1], 1)[0].call == Call("read_pr", {"repo": "d", "n": 91})


def test_files_in_a_listing_are_learnt_by_name():
    listing = "[DIR] docs\r\n[FILE] .gitignore\r\n[FILE] README.md\r\n[FILE] zeta.txt"
    s = lambda d, sep: [Call("ls", {"path": d}, listing), Call("cat", {"path": f"{d}{sep}README.md"}, "hi")]
    p = ResultAwarePredictor(2)
    p.train([s("a", "/"), s("b", "/"), s("c", "/")])
    assert p.predict([Call("ls", {"path": "C:\\x\\d"}, listing)], 1)[0].call.args == {"path": "C:\\x\\d\\README.md"}
    assert p.predict([Call("ls", {"path": "e"}, "[FILE] other.md")], 1)[0].call.args == {"path": "e/other.md"}


def test_habits_of_this_session_are_repeated():
    """The agent reads 20 comments per issue, which training never saw: guess the same for the next issue."""
    p = ResultAwarePredictor(2)
    lst = lambda repo, *n: Call("list", {"repo": repo}, "[" + ",".join(f'{{"number": {x}}}' for x in n) + "]")
    read = lambda repo, n, **k: Call("read", {"repo": repo, "n": n, **k}, "{}")
    p.train([[lst(r, a, b), read(r, a), read(r, b)] for r, a, b in (("a", 11, 12), ("b", 13, 14), ("c", 15, 16))])
    live = [lst("z", 91, 92), read("z", 91, comments=20)]
    assert read("z", 92, comments=20) in [c.call for c in p.predict(live, 3)]
