# 16 - The next web page: ranking links with SIE embeddings

## The problem
On the held-out sessions, web pages were 69 of the 106 seconds of waiting, and SpecProxy hid none of it. Three
reasons, found by reading the 25 web sessions (`data/web` has 16 new ones, recorded so that the next page must
come from a link on the first):
1. The next page's link is usually **relative** (`intro/tutorial01/`), and the predictor only knew full URLs.
2. A page has a median of **21 links**. The one the agent follows sits anywhere from position 0 to 22.
3. Sometimes the agent doesn't follow a link at all: it already knows the address, or it asks for the next chunk
   of the same page, or it adds its own `max_length`. Those can't be guessed from the page.

## What was built
- `links.py: page_links` reads every link on a fetched page, resolves relative ones against the page's address,
  and skips images, files, addresses with a query string (an early call may not open those anyway) and the page
  itself. The predictor learns a `link` source for URL arguments.
- `LinkRanker`: the predictor never sees the task, but agents reading docs follow the same *kinds* of links:
  Quickstart, Tutorial, Getting started, Overview. Each link's anchor text and path is embedded with SIE, and
  scored by its similarity to links followed in training minus its similarity to links on the same pages that
  were skipped (mean of the 3 nearest each). Best first.
- `near:<two words>` source: a number the text spells out. mcp-server-fetch ends a long page with "Call the fetch
  tool with a start_index of 5000"; that is now read exactly, no model needed.
- An argument may now have two sources, when the second is nearly as common as the first: for `fetch`, a link on
  the page *or* the page's own address (its next chunk). Without this, which of the two won depended on which
  sessions were in a calibration fold, and the ranking was sometimes never used.

**Analogy: a librarian who has watched a thousand readers.** They don't know what you're looking for, but they
know that people who open a manual's front page usually go to "Getting started" next.

## Measured
Ranking alone, on the 19 pages where the agent followed a link on the page (each scored by a ranker trained on
the others):

| Ranking | Followed link ranked 1st | In the top 4 |
|---|---|---|
| Document order | 21% | 63% |
| **tencent/R3-embedding-0.6b** | **58%** | 68% |
| Qwen/Qwen3-Embedding-4B | 42% | 63% |
| Snowflake/arctic-embed-l-v2.0 | 37% | 74% |
| BAAI/bge-m3 | 21% | 42% |

The small R3 model wins here: the opposite of tool analogies (note 14), where only the 4B model worked. Pick per
job, by measurement. 19 pages is a small sample.

End to end (replay of the 25 web sessions, each scored by a predictor trained on every other session):

| | `min_score` 0.35 (default) | `min_score` 0.2 |
|---|---|---|
| Links in document order | 0 hits | 0 hits |
| Links ranked by R3 | 0 hits, 7 wasted | **6 hits**, 42 wasted, 3.5% less waiting |

So ranking is what makes a web hit possible at all, but it doesn't clear the default bar: a ranked link is used
about a quarter of the time, because so many next pages aren't on the page. It is therefore **opt-in**:
`predictor.sie_links: true`, best with a lower `speculation.min_score` (around 0.2). An extra fetch of a public
docs page is a cheaper mistake than an extra GitHub call, but it is still a request the agent didn't make.

Cost of the change elsewhere: on the GitHub held-out sessions nothing moves (23 hits, 22 wasted); on the 24
training sessions 31 hits with 29 wasted instead of 25.

## In the proxy
With `sie_links`, the ranker is trained in the background retrain (`predictor_trained`), never during startup:
embedding ~1,500 training links takes a while, and Claude Code gives up on a server after 30 s. Ranking a page's
links is one SIE call on the request path (0.4-1 s for 10-40 links, `sie.link_model`), inside the think gap.

## Watch out for
- SIE fails a whole batch if one text is empty: a bare root URL with no anchor gave `""`. `link_text` now falls
  back to the host, and `embed` never sends an empty string.
- Pure-Python similarity over 1,500 vectors of 2,560 numbers took tens of seconds per page; numpy makes it
  milliseconds. Replay charges compute time, so the slow version also killed every hit.
- "Contents of https://x.org/:": bare URLs drop trailing punctuation, or the guess has a colon on the end.
