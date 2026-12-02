"""Command-line interface: ``openpriorart <command> ...``."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from .epo.bulk import iter_documents


def _update_stats(stats: dict, rec: dict) -> None:
    folder = rec.get("source_folder", "?")
    stats["documents"][folder] += 1
    if "error" in rec:
        stats["errors"][folder] += 1
        return
    if rec.get("is_euro_pct") and not rec.get("has_full_text"):
        stats["bibliographic_only"][folder] += 1
    if rec.get("claims"):
        stats["with_claims"][folder] += 1
        for lang in rec["claims"]:
            stats["claim_languages"][lang] += 1
    srep = rec.get("search_report")
    if srep is not None:
        stats["with_search_report"][folder] += 1
        for cit in srep["citations"]:
            stats["citation_types"][cit["type"]] += 1
            stats["citation_categories"][",".join(cit["categories"]) or "(none)"] += 1
            if cit["rel_claims_raw"] and not cit["rel_claims"]:
                stats["unparsed_rel_claims"][cit["rel_claims_raw"][:40]] += 1
    if rec.get("cited_in_grant"):
        stats["with_grant_citations"][folder] += 1


def cmd_parse_week(args: argparse.Namespace) -> int:
    src = Path(args.weekly_zip)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    folders = args.folders.split(",") if args.folders else None

    keys = [
        "documents",
        "errors",
        "bibliographic_only",
        "with_claims",
        "claim_languages",
        "with_search_report",
        "with_grant_citations",
        "citation_types",
        "citation_categories",
        "unparsed_rel_claims",
    ]
    stats: dict = {k: Counter() for k in keys}
    started = time.time()
    opener = gzip.open if out.suffix == ".gz" else open
    with opener(out, "wt", encoding="utf-8") as fh:
        for n, rec in enumerate(iter_documents(src, folders=folders, limit=args.limit), 1):
            if args.no_description:
                rec.pop("description", None)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _update_stats(stats, rec)
            if n % 500 == 0:
                print(f"  {n} documents ...", file=sys.stderr)

    report = {
        "source": src.name,
        "output": str(out),
        "seconds": round(time.time() - started, 1),
        **{k: dict(v.most_common()) for k, v in stats.items()},
    }
    stats_path = out.with_name(out.name.split(".")[0] + ".stats.json")
    stats_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nWrote {out} and {stats_path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openpriorart", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="show warnings")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("parse-week", help="parse one weekly EP full-text ZIP into JSON Lines")
    p.add_argument("weekly_zip", help="e.g. data/raw/EPRTBJV2025000050001001.zip")
    p.add_argument("--out", required=True, help="output .jsonl or .jsonl.gz")
    p.add_argument("--folders", help="comma-separated, e.g. EPNWA1,EPNWA2,EPNWA3,EPNWB1")
    p.add_argument("--limit", type=int, help="stop after N documents (for quick tests)")
    p.add_argument("--no-description", action="store_true", help="drop description text")
    p.set_defaults(func=cmd_parse_week)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.verbose else logging.ERROR)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
