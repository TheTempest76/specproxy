"""Guessing on tools never seen in training, by analogy between tool embeddings."""
from specproxy.predictor import Call, ResultAwarePredictor
from specproxy.transfer import ToolTransfer

WORDS = ["list", "read", "issue", "pull", "commit", "number", "sha", "owner", "repo", "method"]


def fake_embed(texts):
    """A bag of keywords: enough for the analogy arithmetic to mean something."""
    return [[float(t.lower().count(w)) for w in WORDS] + [2.0] for t in texts]  # + a shared dimension


def _tool(name, desc, props, required=()):
    return {"name": name, "description": desc,
            "inputSchema": {"type": "object", "properties": props, "required": list(required)}}


OWNER_REPO = {"owner": {"description": "owner"}, "repo": {"description": "repo"}}
TOOLS = [
    _tool("list_issues", "list issue", OWNER_REPO, ["owner", "repo"]),
    _tool("issue_read", "read issue", {**OWNER_REPO, "issue_number": {"description": "issue number"},
                                       "method": {"description": "method", "enum": ["get"]}},
          ["owner", "repo", "issue_number"]),
    _tool("list_pull_requests", "list pull", OWNER_REPO, ["owner", "repo"]),
    _tool("pull_request_read", "read pull", {**OWNER_REPO, "pullNumber": {"description": "pull number"},
                                             "method": {"description": "method", "enum": ["get", "get_diff"]}},
          ["owner", "repo", "pullNumber"]),
    _tool("list_commits", "list commit", OWNER_REPO, ["owner", "repo"]),
    _tool("get_commit", "read commit", {**OWNER_REPO, "sha": {"description": "commit sha"}}, ["owner", "repo", "sha"]),
]


def _trained(embed=fake_embed):
    tr = ToolTransfer(TOOLS, embed)
    ready = tr.prepare()
    p = ResultAwarePredictor(transfer=tr if ready else None)
    sessions = []
    for nums in ([5, 4], [9, 8], [3, 2], [7, 6]):
        lst = Call("list_issues", {"owner": "o", "repo": "r"}, "[" + ", ".join(f'{{"number": {n}}}' for n in nums) + "]")
        sessions.append([lst] + [Call("issue_read", {"owner": "o", "repo": "r", "method": "get", "issue_number": n}, "{}")
                                 for n in nums])
    p.train(sessions)
    return p, tr


def test_analogy_finds_the_counterpart_tool_and_arguments():
    _, tr = _trained()
    assert tr.analog("list_pull_requests", ["list_issues", "issue_read"])[0] == "list_issues"
    assert tr.counterpart("list_issues", "issue_read", "list_pull_requests")[0] == "pull_request_read"
    assert tr.counterpart("list_issues", "list_issues", "list_pull_requests")[0] == "list_pull_requests"
    assert tr.arg_map("issue_read", "pull_request_read", ["owner", "repo", "issue_number", "method"]) == {
        "owner": "owner", "repo": "repo", "issue_number": "pullNumber", "method": "method"}
    # get_commit has no "method": dropped; the one empty required argument takes the value from the result
    assert tr.arg_map("issue_read", "get_commit", ["owner", "repo", "issue_number", "method"], ["issue_number"]) == {
        "owner": "owner", "repo": "repo", "issue_number": "sha"}


def test_predicts_on_a_tool_family_never_seen():
    p, _ = _trained()
    hist = [Call("list_pull_requests", {"owner": "x", "repo": "y"}, '[{"number": 71}, {"number": 70}]')]
    top = [c.call for c in p.predict(hist, 2)]
    assert top[0] == Call("pull_request_read", {"owner": "x", "repo": "y", "method": "get", "pullNumber": 71})


def test_takes_the_value_from_the_field_named_like_the_argument():
    """A commit list has no "number": the sha comes from its "sha" field."""
    p, _ = _trained()
    hist = [Call("list_commits", {"owner": "x", "repo": "y"}, '[{"sha": "abc123"}, {"sha": "def456"}]')]
    assert [c.call for c in p.predict(hist, 1)] == [Call("get_commit", {"owner": "x", "repo": "y", "sha": "abc123"})]


def test_enum_and_required_arguments_are_respected():
    _, tr = _trained()
    assert not tr.fits("pull_request_read", {"owner": "x", "repo": "y", "pullNumber": 1, "method": "get_comments"})
    assert not tr.fits("pull_request_read", {"owner": "x", "repo": "y"})
    assert tr.fits("pull_request_read", {"owner": "x", "repo": "y", "pullNumber": 1, "method": "get_diff"})


def test_no_embeddings_means_no_guesses_on_unseen_tools():
    p, _ = _trained(embed=lambda texts: None)  # SIE has no opinion
    hist = [Call("list_pull_requests", {"owner": "x", "repo": "y"}, '[{"number": 71}]')]
    assert not any(c.call.tool == "pull_request_read" for c in p.predict(hist, 4))


def test_explains_an_analogy_and_only_an_analogy():
    p, _ = _trained()
    why = p.explain_transfer("list_commits", "get_commit")
    assert (why["analog"], why["learnt"], why["tool"]) == ("list_issues", "issue_read", "get_commit")
    assert why["renamed"] == {"issue_number": "sha"} and 0 < why["analog_similarity"] <= 1
    assert p.explain_transfer("list_issues", "issue_read") is None  # learnt directly: no embeddings involved
    p.transfer = None
    assert p.explain_transfer("list_commits", "get_commit") is None
