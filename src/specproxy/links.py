"""The next web page: links on a fetched page, ranked by how much they look like links agents follow (SIE).

The predictor never sees the agent's task, only calls and results. But agents reading documentation follow the
same kinds of links again and again: Quickstart, Tutorial, Getting started, Overview. So each link (anchor text +
path) is embedded, and scored by its similarity to links followed in training minus its similarity to links on
the same pages that were not followed. The best few are guessed; any URL still goes through the gate and the
early-call URL check (public https, no query string) before it can run.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable

import numpy as np
from urllib.parse import urldefrag, urljoin, urlparse

Embed = Callable[[list[str]], "list[list[float]] | None"]

_MD_LINK = re.compile(r"(?<!!)\[([^\]]{0,200})\]\(([^)\s]+)\)")  # not ![image](...)
_ASSET = re.compile(r"\.(png|jpe?g|gif|svg|webp|ico|css|js|woff2?|zip|tar|gz|pdf)$", re.I)
_BARE = re.compile(r"https?://[^\s\"'<>)\]]+")


@lru_cache(maxsize=256)  # training asks for the same pages' links again and again
def page_links(page_url: str, text: str) -> list[tuple[str, str]]:
    """(anchor text, absolute URL) for every link in a fetched page, in document order, first anchor kept.
    Markdown links are resolved against the page's address; fragments are dropped. Skipped: the page itself,
    images and other files, and addresses with a query string (an early call may not open those anyway)."""
    found = [(m.group(1).strip(), m.group(2)) for m in _MD_LINK.finditer(text)]
    found += [("", u.rstrip(".,:;!")) for u in _BARE.findall(text)]  # "see https://x.org/." ends at the /
    here = urldefrag(page_url)[0] if page_url else ""
    out, seen = [], set()
    for anchor, href in found:
        url = urldefrag(urljoin(page_url, href) if page_url else href)[0]
        if (not url.startswith(("http://", "https://")) or url == here or url in seen or "?" in url
                or _ASSET.search(urlparse(url).path)):
            continue
        seen.add(url)
        out.append((anchor, url))
    return out  # callers must not change it: it is cached


def link_text(anchor: str, url: str) -> str:
    """What gets embedded: the anchor and the path, which carry the meaning; the host mostly doesn't."""
    p = urlparse(url)
    path = re.sub(r"[/_\-.]+", " ", p.path).strip()
    return f"{anchor} | {path}".strip(" |") or p.netloc or url  # never empty: SIE fails a batch on ""


class LinkRanker:
    """Learns what followed links look like; ranks the links of a new page. Fails open to document order."""

    def __init__(self, embed: Embed, neighbours: int = 3, train_embed: Embed | None = None) -> None:
        """``embed`` ranks a page's links on the request path; ``train_embed`` (default: the same) embeds the
        training links, many at once, so it should be the patient background client."""
        self.embed, self.k = embed, neighbours
        self.train_embed = train_embed or embed
        self.followed = np.zeros((0, 0))
        self.skipped = np.zeros((0, 0))

    def train(self, examples: list[tuple[list[tuple[str, str]], str]]) -> bool:
        """``examples``: (links on a page, the URL the agent opened next). True if embeddings came back."""
        pos, neg = [], []
        for links, chosen in examples:
            for anchor, url in links:
                (pos if url == chosen else neg).append(link_text(anchor, url))
        if not pos:
            return False
        vecs = self.train_embed(pos + neg)
        if not vecs:
            return False
        m = np.asarray(vecs, dtype=np.float32)
        self.followed, self.skipped = m[:len(pos)], m[len(pos):]
        return True

    def _near(self, v: np.ndarray, pool: np.ndarray) -> np.ndarray:
        """Per row of ``v``: mean similarity to its ``k`` nearest rows of ``pool`` (vectors are unit length)."""
        if not len(pool):
            return np.zeros(len(v))
        sims = v @ pool.T
        k = min(self.k, sims.shape[1])
        return np.sort(sims, axis=1)[:, -k:].mean(axis=1)

    def rank(self, links: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """``links`` best first; unchanged if there is nothing learnt or SIE has no opinion."""
        if not len(self.followed) or not links:
            return links
        vecs = self.embed([link_text(a, u) for a, u in links])
        if not vecs:
            return links
        v = np.asarray(vecs, dtype=np.float32)
        score = self._near(v, self.followed) - self._near(v, self.skipped)
        return [links[i] for i in np.argsort(-score, kind="stable")]
