"""``python -m evaluation.pairs {build,import-rewrites,finalize,apply-audit,validate}``."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.pairs", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "build", help="regenerate pairs_unlabelled.jsonl, judge batches and the rewrite request"
    )
    sub.add_parser(
        "import-rewrites", help="convert the judge's rewrites_*.tsv into judge_rewrites.jsonl"
    )
    sub.add_parser(
        "finalize", help="merge judge labels into pairs.jsonl, gold_file.jsonl and audit.csv"
    )
    sub.add_parser(
        "apply-audit", help="merge human labels from audit.csv and print judge-to-human agreement"
    )
    sub.add_parser(
        "validate", help="check pairs.jsonl, gold_file.jsonl and the split without writing"
    )
    args = parser.parse_args(argv)

    if args.command == "build":
        from .build import build

        build()
    elif args.command == "import-rewrites":
        from .finalize import import_rewrites

        import_rewrites()
    elif args.command == "finalize":
        from .finalize import finalize

        finalize()
    elif args.command == "apply-audit":
        from .finalize import apply_audit

        apply_audit()
    elif args.command == "validate":
        from .finalize import validate_outputs

        validate_outputs()
    return 0


if __name__ == "__main__":
    sys.exit(main())
