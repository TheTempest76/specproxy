"""``specproxy`` command line entry point."""
from __future__ import annotations

import argparse
import sys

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
    r = sub.add_parser("replay", help="score the n-gram baseline offline on recorded ledgers")
    r.add_argument("ledgers", nargs="+")
    r.add_argument("--order", type=int, default=2)
    r.add_argument("-k", type=int, default=2)
    args = p.parse_args(argv)

    if args.cmd == "serve":
        from .proxy import serve_stdio
        anyio.run(serve_stdio, load_config(args.config), args.ledger)
    elif args.cmd == "analyze":
        from .analysis import print_report
        print_report(args.ledger)
    elif args.cmd == "replay":
        from .replay import print_replay
        print_replay(args.ledgers, args.order, args.k)


if __name__ == "__main__":
    main(sys.argv[1:])
