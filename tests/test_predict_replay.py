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
    assert r.hits == 0 and r.launched == 0 and r.oracle == 0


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
    assert result_replay(sessions, k=2).hits == len(sessions)  # list -> first get_issue, every time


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
