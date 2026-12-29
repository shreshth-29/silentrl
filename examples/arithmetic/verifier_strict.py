"""The fixed verifier: one final answer after the last '####', compared as a number."""


def score(prompt: str, completion: str, reference: str | None) -> dict:
    if "####" not in completion:
        return {"reward": 0.0, "parsed": False}
    tail = completion.rsplit("####", 1)[1].strip().splitlines()
    ans = tail[0].strip() if tail else ""
    ans = ans.strip("*").rstrip(".").replace(",", "").strip()
    try:
        return {"reward": 1.0 if float(ans) == float(reference) else 0.0, "parsed": True}
    except (TypeError, ValueError):
        return {"reward": 0.0, "parsed": False}
