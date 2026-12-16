# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Common review, result staging and Markdown helpers for validation/compare.py."""

import csv
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .tables import TABLES

V = Path(__file__).resolve().parents[1]
ROOT = V.parent
PATHS = {
    "phantom": "accuracy/endoluminal-catheter-guidewire",
    "rods": "accuracy/endoluminal-rod-mechanics",
    "bending": "parity/endoluminal-guidewire-bending",
    "liver": "parity/surgical-liver-softbody",
    "probe": "convergence/coupled-probe-xpbd",
    "repeatability": "repeatability/endoluminal-repeatability",
    "performance": "performance/sofa-scaling",
}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(value):
    v = float(value)
    require(math.isfinite(v), f"Non-finite measurement {value}")
    return v


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


class Report:
    """Only replace named result paragraphs, individual values and table bodies."""

    def __init__(self, path):
        self.path = path
        self.text = path.read_text()

    def result(self, key, start, value, end="\n\n"):
        # On first use locate the original result by its unique opening. Leave
        # invisible boundaries so subsequent runs can change the conclusion again.
        left, right = f"<!-- result:{key} -->", f"<!-- /result:{key} -->"
        if left in self.text:
            require(self.text.count(left) == self.text.count(right) == 1, f"Ambiguous block {key}")
            a = self.text.index(left)
            b = self.text.index(right, a) + len(right)
        else:
            require(self.text.count(start) == 1, f"Cannot identify {self.path.name} result {key}: {start}")
            a = self.text.index(start)
            b = self.text.index(end, a + len(start)) if end else len(self.text.rstrip())
        require("\n##" not in self.text[a:b] and "\n| " not in self.text[a:b], f"Unexpected section in {key}")
        self.text = self.text[:a] + f"{left}\n{value.strip()}\n{right}" + self.text[b:]

    def between(self, start, end, value):
        require(self.text.count(start) == 1, f"Missing or ambiguous result prefix {start}")
        a = self.text.index(start) + len(start)
        b = self.text.index(end, a)
        require("\n##" not in self.text[a:b] and "\n| " not in self.text[a:b], f"Unexpected section inside {start}")
        self.text = self.text[:a] + str(value) + self.text[b:]

    def summary(self, value):
        self.between("\nsummary: ", "\n", value)

    def check_tables(self, study):
        """Check labels before running simulations and again before publishing their results."""
        for prefix, count, keys in TABLES[study]:
            matches = len(re.findall("^" + re.escape("| " + prefix), self.text, re.M))
            require(matches == count, f"{study}: expected {count} table(s) beginning with {prefix!r}, found {matches}")
            for i in range(count):
                table = self.table(prefix, index=i)
                title = f"{study}: {prefix!r} table {i + 1}"
                require(len(table) == len(keys), f"{title}: expected {len(keys)} rows, found {len(table)}")
                for n, (row, key) in enumerate(zip(table, keys, strict=True), 1):
                    expected = [key] if isinstance(key, str) else list(map(str, key))
                    actual = row[:len(expected)]
                    require(actual == expected, f"{title}, row {n}: expected {expected}, found {actual}")

    def table(self, prefix, rows=None, index=0):
        hits = list(re.finditer("^" + re.escape("| " + prefix), self.text, re.M))
        require(index < len(hits), f"No table beginning with {prefix!r}")
        a = self.text.index("\n", hits[index].start()) + 1
        require(self.text.startswith("| ---", a), f"Missing separator for {prefix}")
        a = self.text.index("\n", a) + 1
        b = self.text.index("\n\n", a)
        old = [[v.strip() for v in line.strip("|").split("|")] for line in self.text[a:b].splitlines()]
        if rows is not None:
            rows = list(rows)
            require(
                len(rows) == len(old) and all(len(x) == len(y) for x, y in zip(rows, old)),
                f"Changed table shape for {prefix}",
            )
            require(
                [str(row[0]) for row in rows] == [row[0] for row in old],
                f"Changed row labels for {prefix}",
            )
            body = "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
            self.text = self.text[:a] + body + self.text[b:]
        return old

    def save(self):
        # Generated results cannot remove or rename any section of the study.
        original = self.path.read_text()
        for pattern in (r"^#{1,6} .*", r"^```.*", r"^!\[.*?\]\((.*?)\)"):
            require(
                re.findall(pattern, original, re.M) == re.findall(pattern, self.text, re.M),
                f"Unexpected structural edit to {self.path}",
            )
        self.path.write_text(self.text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest() if path.exists() else None


def atomic_copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copy2(src, temp)
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


class Review:
    def __init__(self, tmp, args):
        self.tmp, self.args = tmp, args
        self.stage = tmp / "validation"
        self.revision = git("rev-parse", "HEAD")
        self.data = Path(os.environ.get("I4H_DATA", ROOT / "data")).resolve()
        self.scores = []
        self.targets = set()
        self.baseline = {}
        # Start with tracked inputs from the working tree, including local edits.
        # Never let a symlink redirect a renderer back into the checkout.
        for name in git("ls-files", "-z", "--", "validation").rstrip("\0").split("\0"):
            rel = Path(name).relative_to("validation")
            src, dst = V / rel, self.stage / rel
            require(src.resolve() == src and src.is_file(), f"Missing input or symlink: {src}")
            self.baseline[rel] = digest(src)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        # Newly accepted results may still be untracked when the next campaign starts.
        for study in PATHS.values():
            for path in (V / study / "raw").rglob("*"):
                rel = path.relative_to(V)
                if rel not in self.baseline and path.is_file() and path.resolve() == path:
                    self.baseline[rel] = digest(path)
        self.index = Report(self.stage / "README.md")
        self.publish(self.index.path)
        self.cmd_id = 0

    def check_tables(self, selected):
        for study in selected:
            Report(self.stage / PATHS[study] / "REPORT.md").check_tables(study)

    def start(self, study):
        self.study = study
        self.base = V / PATHS[study]
        self.folder = self.stage / PATHS[study]
        self.work = self.tmp / study
        self.work.mkdir()
        self.doc = Report(self.folder / "REPORT.md")
        self.publish(self.doc.path)

    def publish(self, *paths):
        for path in paths:
            rel = path.relative_to(self.stage)
            require(path.resolve() == path and ".." not in rel.parts, f"Unsafe path {path}")
            require(
                rel.name in ("REPORT.md", "README.md", "criterion-check.json", "results.json")
                or "figures" in rel.parts
                or "raw" in rel.parts
                or "elastrat" in rel.parts,
                f"Unexpected output {rel}",
            )
            self.targets.add(rel)

    def run(self, *args, python=sys.executable, accept=(0,)):
        self.cmd_id += 1
        log = self.work / f"{self.cmd_id}.log"
        sources = [str(p) for p in sorted(ROOT.glob("*/src"))]
        # An Isaac Lab interpreter must use its own installed dependencies,
        # even when uv provided an overlay for the plotting process.
        paths = sources + ([os.environ.get("PYTHONPATH", "")] if python == sys.executable else [])
        child = dict(
            os.environ,
            I4H_DATA=str(self.data),
            PYTHONPATH=os.pathsep.join(filter(None, paths)),
            MPLBACKEND="Agg",
            PYTHONDONTWRITEBYTECODE="1",
        )
        cmd = [str(v) for v in (python, *args)]
        if self.args.details:
            print(f"  {Path(cmd[1]).name} {' '.join(cmd[2:])}", flush=True)
        with log.open("w") as stream:
            proc = subprocess.run(cmd, cwd=ROOT, env=child, stdout=stream, stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        require(proc.returncode in accept, f"{cmd[1]} exited {proc.returncode}\n{text[-1800:]}")
        return text

    def score(self, name, old, new, fmt=".3f", higher=False, detail=False):
        # Use displayed precision so a hidden decimal does not flip a verdict.
        a, b = [format(number(x), fmt) for x in (old, new)]
        delta = (float(b) - float(a)) * (1 if higher else -1)
        verdict = "better" if delta > 0 else "worse" if delta < 0 else "same"
        self.scores.append((self.study, name, a, b, verdict, detail))

    def summary(self):
        print("\nStudy           Metric                                  Report       Current   Change")
        for study, metric, old, new, verdict, detail in self.scores:
            if self.args.details or not detail:
                print(f"{study:<15} {metric:<33} {old:>12}  {new:>12}   {verdict}")
        counts = Counter((r[0], r[4]) for r in self.scores if r[5])
        if counts:
            print("\nIndividual measurements  Better  Worse   Same")
            for study in dict.fromkeys(k[0] for k in counts):
                values = "".join(f"{counts[study, k]:>7}" for k in ("better", "worse", "same"))
                print(f"{study:<24}{values}")
        print("Lower errors, times and memory are better. Higher rates and pass counts are better.")

    def changes(self):
        changed = []
        for rel in sorted(self.targets):
            src, dest = self.stage / rel, V / rel
            require(src.is_file() and src.stat().st_size and src.resolve() == src, f"Missing output {rel}")
            require(
                dest.resolve() == dest and digest(dest) == self.baseline.get(rel), f"File changed during review: {rel}"
            )
            if digest(src) != self.baseline.get(rel):
                changed.append(rel)
        return changed

    def apply(self, changed):
        require(git("rev-parse", "HEAD") == self.revision, "Revision changed during the comparison")
        require(changed == self.changes(), "Outputs changed during the review")
        backup = self.tmp / "backup"
        done = []
        try:
            for rel in changed:
                path = V / rel
                require(path.resolve() == path and digest(path) == self.baseline.get(rel), f"Concurrent edit: {rel}")
                if path.exists():
                    (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, backup / rel)
                done.append(rel)
                atomic_copy(self.stage / rel, path)
        except BaseException:
            for rel in reversed(done):
                if (backup / rel).exists():
                    atomic_copy(backup / rel, V / rel)
                else:
                    (V / rel).unlink(missing_ok=True)
            raise

    def review(self):
        self.index.save()
        changed = self.changes()
        if not changed:
            print("No report or evidence changes.")
            return
        print(f"\n{len(changed)} changed files in validation/ (reports, measurements and figures).")
        for rel in changed:
            if rel.suffix == ".md":
                print(f"  {rel}")
                if self.args.diff:
                    print(
                        "".join(
                            difflib.unified_diff(
                                (V / rel).read_text().splitlines(True),
                                (self.stage / rel).read_text().splitlines(True),
                                "reported",
                                "candidate",
                            )
                        )
                    )
        answer = self.args.answer
        while not answer:
            try:
                choice = input("Replace the listed results and their evidence? [y/N] ").strip().upper() or "N"
            except EOFError:
                choice = "N"
            if choice in ("Y", "N"):
                answer = choice
        if answer == "Y":
            self.apply(changed)
            print("Updated the working tree. No commit or push was made.")
        else:
            print("Discarded proposed updates. The working tree is unchanged.")
