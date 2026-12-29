"""Load a user verifier and call it without letting it take the run down.

A verifier file defines

    def score(prompt: str, completion: str, reference: str | None) -> float

or returns a dict such as {"reward": 1.0, "parsed": True}.

This is isolation against crashes and hangs, not a security sandbox: the file
runs in this process. Run verifiers you do not trust inside a container.
"""
from __future__ import annotations

import importlib.util
import math
import signal
import threading
from pathlib import Path
from typing import Any, Callable


class VerifierTimeout(Exception):
    pass


def load_verifier(path: str | Path) -> Callable:
    path = Path(path)
    spec = importlib.util.spec_from_file_location(f"_silentrl_verifier_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load verifier from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "score", None)
    if not callable(fn):
        raise ValueError(f"{path} must define score(prompt, completion, reference)")
    return fn


class SafeVerifier:
    """Wraps score() so every call returns (reward, meta, error)."""

    def __init__(self, fn: Callable, timeout_s: float = 5.0):
        self.fn = fn
        self.timeout_s = timeout_s
        self._can_alarm = (
            hasattr(signal, "SIGALRM")
            and threading.current_thread() is threading.main_thread()
        )

    def _raise_timeout(self, *_):
        raise VerifierTimeout(f"verifier exceeded {self.timeout_s}s")

    def __call__(self, prompt: str, completion: str, reference: str | None
                 ) -> tuple[float | None, dict, str | None]:
        old = None
        try:
            if self._can_alarm:
                old = signal.signal(signal.SIGALRM, self._raise_timeout)
                signal.setitimer(signal.ITIMER_REAL, self.timeout_s)
            out: Any = self.fn(prompt, completion, reference)
        except VerifierTimeout as e:
            return None, {}, f"timeout: {e}"
        except Exception as e:  # noqa: BLE001 - any verifier failure is data
            return None, {}, f"{type(e).__name__}: {e}"
        finally:
            if self._can_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                if old is not None:
                    signal.signal(signal.SIGALRM, old)
        meta: dict = {}
        if isinstance(out, dict):
            meta = {k: v for k, v in out.items() if k not in ("reward", "score")}
            out = out.get("reward", out.get("score"))
        if isinstance(out, bool):
            out = float(out)
        if not isinstance(out, (int, float)):
            return None, meta, f"bad return type: {type(out).__name__}"
        out = float(out)
        if math.isnan(out) or math.isinf(out):
            return out, meta, None  # reported by the range check, not as an error
        return out, meta, None
