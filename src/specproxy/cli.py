"""``specproxy`` command line entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anyio

from .config import load_config


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="specproxy")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the proxy over stdio")
    s.add_argument("-c", "--config", default="specproxy.yaml")
    s.add_argument("--ledger", default=None, help="ledger path (default: <ledger_dir>/ledger-<ts>.jsonl)")
    a = sub.add_parser("analyze", help="oracle ceiling and session stats from a ledger")
    a.add_argument("ledger")
    r = sub.add_parser("replay", help="score a predictor offline on recorded ledgers")
    r.add_argument("ledgers", nargs="+")
    r.add_argument("--order", type=int, default=2)
    r.add_argument("-k", type=int, default=4)
    r.add_argument("--predictor", choices=["ngram", "result"], default="ngram")
    r.add_argument("--min-score", type=float, default=None, help="launch threshold (default: the config's)")
    r.add_argument("--tools", default=None, metavar="JSON",
                   help="tool list (scripts/dump_tools.py): with --sie, guess on unseen tools by embedding analogy")
    r.add_argument("--train", nargs="+", default=None, metavar="LEDGER",
                   help="learn only from these and score the others (held-out test); default leave-one-out")
    r.add_argument("--sie", metavar="CONFIG", default=None,
                   help="use SIE with this config's sie: section (sends redacted results to SIE)")
    r.add_argument("--use", choices=["rerank", "entities", "both", "none"], default="rerank",
                   help="with --sie: rerank candidates, pull prose arguments with GLiNER, both, or none (e.g. --tools only)")
    e = sub.add_parser("eval-classifier", help="score read-only classifiers against upstream tool annotations")
    e.add_argument("-c", "--config", default="specproxy.yaml")
    e.add_argument("--model", action="append", default=None, help="SIE zero-shot model (repeatable)")
    d = sub.add_parser("demo", help="web page replaying a recorded session with and without SpecProxy, live")
    d.add_argument("-c", "--config", default="specproxy.yaml")
    d.add_argument("--sessions", default="data/sessions", help="folder of recorded ledgers")
    d.add_argument("--port", type=int, default=8765)
    d.add_argument("--race-train", nargs="*", default=["data/sessions/*.jsonl", "data/heldout/*.jsonl",
                                                       "data/web/*.jsonl"],
                   help="ledgers the live racing agent's predictor learns from (globs)")
    w = sub.add_parser("watch", help="live view of the proxy: follows the newest ledger and prints guesses and hits")
    w.add_argument("-c", "--config", default="specproxy.yaml")
    w.add_argument("--file", default=None, help="follow this ledger instead of the newest one")
    args = p.parse_args(argv)

    if args.cmd == "serve":
        from .proxy import serve_stdio
        anyio.run(serve_stdio, load_config(args.config), args.ledger)
    elif args.cmd == "analyze":
        from .analysis import print_report
        print_report(args.ledger)
    elif args.cmd == "demo":
        from .demo import serve_demo
        serve_demo(load_config(args.config), args.sessions, args.port, args.config, args.race_train)
    elif args.cmd == "watch":
        from .watch import watch
        watch(load_config(args.config).ledger_dir, args.file)
    elif args.cmd == "eval-classifier":
        from .classifier_eval import evaluate
        cfg = load_config(args.config)
        anyio.run(evaluate, cfg, args.model or [cfg.sie.classifier_model])
    elif args.cmd == "replay":
        from .replay import print_replay
        sie = None
        if args.sie:
            from .sie_client import make_sie_client
            sie = make_sie_client(load_config(args.sie).sie)
            if hasattr(sie, "warm_up"):
                # offline: wait for capacity on the first call instead of skipping
                sie._warm = sie._entities_warm = True
        transfer = None
        if args.tools and sie is not None:
            import json
            from .transfer import ToolTransfer
            transfer = ToolTransfer(json.loads(Path(args.tools).read_text(encoding="utf-8")), sie.embed)
            transfer = transfer if transfer.prepare() else None
        rerank = sie if args.use in ("rerank", "both") else None
        entities = sie if args.use in ("entities", "both") else None
        from .config import SpeculationConfig
        spec = SpeculationConfig() if args.min_score is None else SpeculationConfig(min_score=args.min_score)
        print_replay(args.ledgers, args.order, args.k, args.predictor, rerank, entities=entities, spec=spec,
                     train_paths=args.train, transfer=transfer)


if __name__ == "__main__":
    main(sys.argv[1:])
