"""The next web page: links on a page, ranked like the ones agents followed."""
from specproxy.links import LinkRanker, link_text, page_links
from specproxy.predictor import Call, ResultAwarePredictor, extract_values, find_sources

PAGE = """Contents of https://docs.example.org/en/:
![logo](img/logo.png) [Home](/) [Blog](https://blog.example.org/post?id=3)
[Changelog](changelog/) [Quickstart](user/quickstart/) [API](api/#top) see https://example.org/about.
<error>Content truncated. Call the fetch tool with a start_index of 5000 to get more content.</error>"""


def test_page_links_resolve_and_skip_images_queries_and_the_page_itself():
    links = page_links("https://docs.example.org/en/", PAGE)
    assert links == [("Home", "https://docs.example.org/"), ("Changelog", "https://docs.example.org/en/changelog/"),
                     ("Quickstart", "https://docs.example.org/en/user/quickstart/"),
                     ("API", "https://docs.example.org/en/api/"), ("", "https://example.org/about")]
    assert link_text("", "https://example.org/") == "example.org"   # never empty: SIE fails a batch on ""


def test_sources_for_links_and_spelled_out_numbers():
    assert find_sources(PAGE, "https://docs.example.org/en/user/quickstart/", "https://docs.example.org/en/") == {"link"}
    assert find_sources(PAGE, 5000) == {"near:start_index of"}
    assert extract_values(PAGE, "near:start_index of") == [5000]
    assert extract_values(PAGE, "url")[0] == "https://docs.example.org/en/"   # "...en/:" without the colon


def fake_embed(texts):
    words = ["quickstart", "tutorial", "start", "changelog", "blog", "api", "home"]
    return [[float(w in t.lower()) for w in words] + [0.1] for t in texts]


def test_ranker_puts_links_like_followed_ones_first():
    r = LinkRanker(fake_embed, neighbours=1)
    seen = [("Changelog", "https://a.org/changelog/"), ("Tutorial", "https://a.org/tutorial/"), ("API", "https://a.org/api/")]
    assert r.train([(seen, "https://a.org/tutorial/"), ([("Home", "https://b.org/"), ("Quickstart", "https://b.org/qs/")],
                                                       "https://b.org/qs/")])
    ranked = r.rank(page_links("https://docs.example.org/en/", PAGE))
    assert ranked[0][1] == "https://docs.example.org/en/user/quickstart/"


def test_ranker_without_embeddings_keeps_document_order():
    r = LinkRanker(lambda texts: None)
    links = page_links("https://docs.example.org/en/", PAGE)
    assert not r.train([(links, links[2][1])]) and r.rank(links) == links


def test_predictor_guesses_the_ranked_link():
    def session(site, follow):
        page = f"[Changelog](changelog/) [Blog](blog/) [{follow}]({follow.lower()}/)"
        return [Call("fetch", {"url": f"https://{site}/"}, page), Call("fetch", {"url": f"https://{site}/{follow.lower()}/"}, "x")]
    sessions = [session("a.org", "Quickstart"), session("b.org", "Tutorial"), session("c.org", "Quickstart"),
                session("d.org", "Tutorial")]
    p = ResultAwarePredictor(links=LinkRanker(fake_embed, neighbours=1))
    p.train(sessions)
    hist = [Call("fetch", {"url": "https://new.org/"}, "[Blog](blog/) [Changelog](changelog/) [Quickstart](quickstart/)")]
    assert p.predict(hist, 1)[0].call.args == {"url": "https://new.org/quickstart/"}
