# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare this i4h checkout with the published validation results, then review updates."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from _compare.core import PATHS, ROOT, Review, V
from _compare.devices import bending, phantom, rods
from _compare.liver import liver
from _compare.performance import performance
from _compare.stability import probe, repeatability

STUDIES = {
    "phantom": phantom,
    "rods": rods,
    "bending": bending,
    "liver": liver,
    "probe": probe,
    "repeatability": repeatability,
    "performance": performance,
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(STUDIES), nargs="+", help="select one or more studies (default: all)")
    parser.add_argument("--details", action="store_true", help="include the individual measurement comparisons")
    parser.add_argument("--diff", action="store_true", help="show the proposed Markdown diff before deciding")
    parser.add_argument(
        "--lab-python", default=os.environ.get("LAB_PY"), help="Isaac Lab interpreter (default: LAB_PY)"
    )
    parser.add_argument(
        "--skip-lab", action="store_true", help="retain previous Isaac Lab results in the performance report"
    )
    answers = parser.add_mutually_exclusive_group()
    answers.add_argument(
        "--answer",
        "--default",
        type=str.upper,
        choices=["Y", "N"],
        help="answer without prompting (default: ask, empty input discards)",
    )
    answers.add_argument(
        "--yes", action="store_const", dest="answer", const="Y", help="apply after all selected studies complete"
    )
    answers.add_argument(
        "--no", action="store_const", dest="answer", const="N", help="compare, then discard all new results"
    )
    args = parser.parse_args()
    if not args.only and {p.parent.relative_to(V).as_posix() for p in V.glob("*/*/REPORT.md")} != set(PATHS.values()):
        parser.error("The study list has changed. Register the new report or explicitly select --only.")
    if "performance" in (args.only or STUDIES) and not args.skip_lab and not args.lab_python:
        parser.error(
            "Full performance measurement requires LAB_PY or --lab-python. Use --skip-lab to retain existing Isaac Lab results."
        )
    return args


def main():
    args = arguments()
    os.chdir(ROOT)
    selected = list(dict.fromkeys(args.only or STUDIES))
    with tempfile.TemporaryDirectory(prefix="i4h-review-") as tmp:
        review = Review(Path(tmp), args)
        print(f"Comparing the working tree at {review.revision[:12]} with the published results.")
        if args.skip_lab and "performance" in selected:
            print("Isaac Lab tasks excluded. Their existing results will be retained.")
        try:
            review.check_tables(selected)
        except ValueError as exc:
            print(f"Cannot match report rows. {exc}. No changes applied.", file=sys.stderr)
            return 1
        failed = []
        for i, name in enumerate(selected, 1):
            print(f"\n[{i}/{len(selected)}] {name}", flush=True)
            start = len(review.scores)
            try:
                review.start(name)
                STUDIES[name](review)
                review.doc.check_tables(name)
                review.doc.save()
            except Exception as exc:
                del review.scores[start:]
                failed.append(name)
                print(f"{name} unavailable: {exc}", file=sys.stderr, flush=True)
        review.summary()
        if failed:
            print("Incomplete studies: " + ", ".join(failed) + ". Discarded all changes.", file=sys.stderr)
            return 1
        review.review()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Interrupted. No pending results applied.")
