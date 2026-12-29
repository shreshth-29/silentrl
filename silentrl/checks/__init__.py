"""Check registry. A check is a function Context -> Finding | list | None."""
from __future__ import annotations

from ..findings import Context, Finding
from . import data, drift, environment, reward, sampler, signal

ALL_CHECKS = (
    data.CHECKS + reward.CHECKS + signal.CHECKS + sampler.CHECKS
    + environment.CHECKS + drift.CHECKS
)


def run_checks(ctx: Context, checks=None) -> list[Finding]:
    findings: list[Finding] = []
    for fn in checks or ALL_CHECKS:
        try:
            out = fn(ctx)
        except Exception as e:  # noqa: BLE001 - one broken check must not hide the rest
            out = Finding(fn.__name__, "data", "info", f"Check {fn.__name__} crashed",
                          f"{type(e).__name__}: {e}", "This is a bug in the tool. Please report it.")
        if out is None:
            continue
        findings.extend(out if isinstance(out, list) else [out])
    return findings
