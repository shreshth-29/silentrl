"""Render findings as terminal text, markdown and JSON."""
from __future__ import annotations

import json
import textwrap
from collections import Counter

from .findings import CATEGORIES, SEVERITIES, Finding

_MARK = {"fail": "FAIL", "warn": "WARN", "info": "info", "pass": " ok ", "skip": "skip"}


def _sorted(findings: list[Finding]) -> list[Finding]:
    cat_order = {c: i for i, c in enumerate(CATEGORIES)}
    sev_order = {s: i for i, s in enumerate(SEVERITIES)}
    return sorted(findings, key=lambda f: (cat_order.get(f.category, 99), sev_order[f.severity]))


def counts(findings: list[Finding]) -> Counter:
    return Counter(f.severity for f in findings)


def verdict(findings: list[Finding]) -> str:
    c = counts(findings)
    if c["fail"]:
        return "FAILURES FOUND"
    if c["warn"]:
        return "WARNINGS TO REVIEW"
    return "NO SILENT FAILURE FOUND"


def to_text(findings: list[Finding], title: str, verbose: bool = False, width: int = 96) -> str:
    c = counts(findings)
    out = [title, "=" * len(title),
           f"{c['fail']} fail, {c['warn']} warn, {c['info']} info, {c['pass']} passed, "
           f"{c['skip']} skipped  ->  {verdict(findings)}", ""]
    current = None
    for f in _sorted(findings):
        if f.severity in ("pass", "skip") and not verbose:
            continue
        if f.category != current:
            current = f.category
            out += [f"[{CATEGORIES.get(current, current)}]"]
        out.append(f"  {_MARK[f.severity]}  {f.title}  ({f.check})")
        if f.severity in ("fail", "warn", "info") or verbose:
            for label, body in (("what", f.evidence), ("fix", f.suggestion)):
                if body:
                    wrapped = textwrap.wrap(body, width - 14) or [""]
                    out.append(f"        {label:>4}: {wrapped[0]}")
                    out += [" " * 14 + w for w in wrapped[1:]]
        out.append("")
    skipped = [f for f in findings if f.severity == "skip"]
    if skipped and not verbose:
        out.append("Not checked (missing inputs):")
        out += [f"  - {f.title}. {f.evidence}" for f in skipped]
    return "\n".join(out).rstrip() + "\n"


def to_markdown(findings: list[Finding], title: str, header: dict | None = None) -> str:
    c = counts(findings)
    md = [f"# {title}", "",
          f"**{verdict(findings)}**: {c['fail']} fail, {c['warn']} warn, {c['info']} info, "
          f"{c['pass']} passed, {c['skip']} skipped.", ""]
    if header:
        md += ["| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in header.items()] + [""]
    current = None
    for f in _sorted(findings):
        if f.severity in ("pass", "skip"):
            continue
        if f.category != current:
            current = f.category
            md += [f"## {CATEGORIES.get(current, current)}", ""]
        md += [f"### {_MARK[f.severity].strip().upper()}: {f.title}", "",
               f"`{f.check}`", ""]
        if f.evidence:
            md += [f"**What was found.** {f.evidence}", ""]
        if f.suggestion:
            md += [f"**What to do.** {f.suggestion}", ""]
    passed = [f for f in _sorted(findings) if f.severity == "pass"]
    if passed:
        md += ["## Passed", ""] + [f"- {f.title} (`{f.check}`). {f.evidence}" for f in passed] + [""]
    skipped = [f for f in findings if f.severity == "skip"]
    if skipped:
        md += ["## Not checked", ""] + [f"- {f.title}. {f.evidence}" for f in skipped] + [""]
    return "\n".join(md)


def to_json(findings: list[Finding], header: dict | None = None, extra: dict | None = None) -> str:
    return json.dumps(
        {"verdict": verdict(findings), "counts": dict(counts(findings)),
         "header": header or {}, "findings": [f.to_dict() for f in _sorted(findings)],
         **(extra or {})},
        indent=2, default=str,
    )
