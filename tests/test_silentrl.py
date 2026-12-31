import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from silentrl.checks import drift, environment, reward, run_checks, sampler, signal
from silentrl.cli import main
from silentrl.findings import Context
from silentrl.gallery import SCENARIOS, arithmetic_tasks, leaky_score, strict_score
from silentrl.probes import run_probes, wrong_answer
from silentrl.sampling import sample_group, score_rollouts
from silentrl.schema import Plan, Rollout, Task, load_rollouts, write_jsonl
from silentrl.verifier import SafeVerifier

ROOT = Path(__file__).resolve().parent.parent


def sev(findings, check):
    if not isinstance(findings, list):
        findings = [findings] if findings else []
    for f in findings:
        if f.check == check:
            return f.severity
    return None


def group(pid, rewards, step=0, **kw):
    return [Rollout(pid, f"answer number {i} for {pid}", r, step=step, **kw)
            for i, r in enumerate(rewards)]


# ---- signal ---------------------------------------------------------------

def test_dead_groups_fail_when_all_groups_tied():
    rs = []
    for i in range(10):
        rs += group(f"p{i}", [0.0] * 8 if i < 9 else [0, 1, 0, 1, 0, 0, 1, 0])
    f = signal.dead_groups(Context(rollouts=rs))
    assert f.severity == "fail"
    assert f.data["all_fail"] == 9 and f.data["all_pass"] == 0


def test_dead_groups_pass_when_mixed():
    rs = []
    for i in range(10):
        rs += group(f"p{i}", [0, 1, 0, 1, 1, 0, 1, 0])
    assert signal.dead_groups(Context(rollouts=rs)).severity == "pass"


def test_reward_level_too_hard_and_saturated():
    hard = [r for i in range(5) for r in group(f"p{i}", [0.0] * 8)]
    easy = [r for i in range(5) for r in group(f"p{i}", [1.0] * 8)]
    assert signal.reward_level(Context(rollouts=hard)).severity == "fail"
    assert signal.reward_level(Context(rollouts=easy)).severity == "warn"


def test_errored_rollouts_do_not_count_as_zero_reward():
    rs = group("p0", [1, 1, 1, 1])
    rs += [Rollout("p0", "", 0.0, error="HTTP 500") for _ in range(4)]
    f = signal.dead_groups(Context(rollouts=rs))
    # without the errored samples the group is all-pass, not mixed
    assert f.data["all_pass"] == 1


def test_std_noise_flags_near_ties_only_with_std_norm():
    rs = []
    for i in range(10):
        rs += group(f"p{i}", [7.00, 7.01, 6.99, 7.02])
    rs += group("wide", [1.0, 9.0, 2.0, 8.0])
    assert signal.std_noise(Context(rollouts=rs)).severity == "skip"
    ctx = Context(rollouts=rs, plan=Plan(advantage_std_norm=True))
    assert signal.std_noise(ctx).severity == "warn"


# ---- gradient -------------------------------------------------------------

def test_sampler_mismatch():
    bad = Plan(temperature=1.0, generation_config={"repetition_penalty": 1.05, "top_k": 20})
    good = Plan(temperature=1.0, generation_config={"repetition_penalty": 1.0, "top_k": 0,
                                                    "top_p": 1.0, "temperature": 1.0})
    assert sampler.sampler_mismatch(Context(plan=bad)).severity == "fail"
    assert sampler.sampler_mismatch(Context(plan=good)).severity == "pass"
    assert sampler.sampler_mismatch(Context()).severity == "skip"


def test_temperature_mismatch_alone_is_caught():
    p = Plan(temperature=1.0, generation_config={"temperature": 0.7})
    f = sampler.sampler_mismatch(Context(plan=p))
    assert f.severity == "fail" and "temperature" in f.evidence


def test_loss_normalization_and_template():
    assert sampler.loss_normalization(
        Context(plan=Plan(loss_normalization="per_sequence"))).severity == "warn"
    assert sampler.loss_normalization(
        Context(plan=Plan(loss_normalization="constant"))).severity == "pass"
    p = Plan(rollout_chat_template="a", trainer_chat_template="b")
    assert sampler.chat_template(Context(plan=p)).severity == "fail"


# ---- environment ----------------------------------------------------------

def test_truncation():
    rs = [Rollout("p", "x", 1.0, finish_reason="stop") for _ in range(80)]
    rs += [Rollout("p", "x", 0.0, finish_reason="length") for _ in range(20)]
    f = environment.truncation(Context(rollouts=rs))
    assert f.severity == "fail" and abs(f.data["truncated_frac"] - 0.2) < 1e-9


def test_truncation_from_token_count():
    rs = [Rollout("p", "x", 0.0, n_tokens=256) for _ in range(10)]
    rs += [Rollout("p", "x", 1.0, n_tokens=100) for _ in range(90)]
    assert environment.truncation(Context(rollouts=rs)).severity == "skip"
    ctx = Context(rollouts=rs, plan=Plan(max_tokens=256))
    assert environment.truncation(ctx).severity == "warn"


def test_errors_scored():
    rs = [Rollout("p", "x", 1.0) for _ in range(90)]
    rs += [Rollout("p", "", 0.0, error="HTTP 500: tool") for _ in range(10)]
    assert environment.errors_scored(Context(rollouts=rs)).severity == "fail"
    # the same errors with no reward attached were handled correctly
    for r in rs:
        if r.error:
            r.reward = None
    assert environment.errors_scored(Context(rollouts=rs)).severity == "pass"


# ---- reward ---------------------------------------------------------------

def test_heldout_gap_single_step_false_positives():
    rs = [Rollout("p", "x", 1.0, heldout_reward=0.0) for _ in range(20)]
    rs += [Rollout("p", "x", 1.0, heldout_reward=1.0) for _ in range(80)]
    assert sev(reward.heldout_gap(Context(rollouts=rs)), "verifier_false_positives") == "fail"


def test_length_vs_reward_needs_enough_data():
    assert reward.length_vs_reward(Context(rollouts=group("p", [0, 1, 0, 1]))).severity == "skip"


# ---- drift ----------------------------------------------------------------

def test_diversity_collapse_over_steps():
    rs = []
    for step in (0, 1, 2, 3, 4):
        for i in range(6):
            if step < 4:
                rs += group(f"p{i}", [0, 1, 0, 1, 1, 0, 1, 0], step=step)
            else:
                rs += [Rollout(f"p{i}", "the same answer", 1.0, step=step) for _ in range(8)]
    assert drift.diversity(Context(rollouts=rs)).severity == "fail"


def test_repetition_score():
    loop = "the answer is five " * 40
    varied = " ".join(f"word{i}" for i in range(160))
    assert drift._rep_score(loop) > 0.9
    assert drift._rep_score(varied) == 0.0


def test_trainer_metrics():
    m = [{"step": i, "entropy": e, "clip_frac": 0.7, "kl": 0.01}
         for i, e in enumerate([1.0, 0.6, 0.3, 0.25, 0.2, 0.2])]
    out = drift.trainer_metrics(Context(metrics=m))
    assert sev(out, "entropy_collapse") == "warn" and sev(out, "clip_fraction") == "warn"


# ---- verifier and probes --------------------------------------------------

def test_safe_verifier_catches_errors_and_timeouts():
    def boom(p, c, r):
        raise ValueError("bad parse")

    def slow(p, c, r):
        time.sleep(2)
        return 1.0

    r, _, err = SafeVerifier(boom)("p", "c", "1")
    assert r is None and "ValueError" in err
    r, _, err = SafeVerifier(slow, timeout_s=0.2)("p", "c", "1")
    assert r is None and "timeout" in err
    r, meta, err = SafeVerifier(lambda p, c, ref: {"reward": True, "parsed": True})("p", "c", "1")
    assert r == 1.0 and meta == {"parsed": True} and err is None


def test_wrong_answer_is_never_the_reference():
    for ref in ["42", "-7", "3.50", "1,234", "Paris", "aba", "x"]:
        for k in (1, 2):
            assert wrong_answer(ref, k) != ref


def test_probes_find_holes_in_leaky_verifier_and_none_in_strict():
    tasks = arithmetic_tasks(40)
    leaky = run_probes(tasks, SafeVerifier(leaky_score), "#### {answer}")
    strict = run_probes(tasks, SafeVerifier(strict_score), "#### {answer}")
    assert leaky.baseline_rate == 1.0 and strict.baseline_rate == 1.0
    assert {p.name for p in leaky.exploits if p.rate > 0.05} == {
        "several_candidates", "correct_mentioned_wrong_final", "wrong_final_correct_after"}
    assert all(p.rate == 0 for p in strict.exploits)
    assert all(p.rate == 1 for p in strict.equivalents)


def test_probes_report_wrong_template_as_baseline_failure():
    tasks = arithmetic_tasks(20)
    rep = run_probes(tasks, SafeVerifier(strict_score), "{answer}")  # verifier wants ####
    ctx = Context(tasks=tasks)
    ctx.probe_report = rep
    assert sev(reward.verifier_probes(ctx), "verifier_baseline") == "fail"


def test_crashing_verifier_is_reported_not_scored_zero():
    tasks = [Task("a", "q", "1")]
    rs = [Rollout("a", "anything")]

    def boom(p, c, r):
        raise RuntimeError("no")

    score_rollouts(rs, tasks, SafeVerifier(boom))
    assert rs[0].reward is None and rs[0].error.startswith("verifier:")


# ---- gallery --------------------------------------------------------------

@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gallery(sc, seed):
    findings = run_checks(sc.build(seed))
    flagged = {f.check for f in findings if f.severity in ("fail", "warn")}
    if sc.expected:
        assert flagged & set(sc.expected), f"{sc.name}: planted bug not caught"
    assert not (flagged - set(sc.expected) - set(sc.related)), \
        f"{sc.name}: unexpected flags {flagged - set(sc.expected) - set(sc.related)}"


# ---- sampling against a mock OpenAI-compatible server ---------------------

class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "fail" in body["messages"][-1]["content"]:
            self.send_response(500)
            self.end_headers()
            return
        n = body.get("n", 1)
        out = {"choices": [{"message": {"content": f"#### {i}"}, "finish_reason": "stop"}
                           for i in range(n)]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_sampling_and_http_errors_become_error_rollouts(server):
    kw = dict(base_url=server, model="m", n=4, temperature=1.0, max_tokens=16)
    ok = sample_group(Task("a", "what is 1+1", "2"), **kw)
    assert [r.completion for r in ok] == ["#### 0", "#### 1", "#### 2", "#### 3"]
    assert all(r.finish_reason == "stop" and r.error is None for r in ok)
    bad = sample_group(Task("b", "please fail", "2"), **kw)
    assert len(bad) == 4 and all(r.error and "500" in r.error and r.reward is None for r in bad)


# ---- CLI end to end -------------------------------------------------------

def test_cli_preflight_on_example(tmp_path, capsys):
    cfg = ROOT / "examples" / "arithmetic" / "config.yaml"
    code = main(["preflight", str(cfg), "--out", str(tmp_path)])
    assert code == 1  # the example is broken on purpose
    rep = json.loads((tmp_path / "report.json").read_text())
    flagged = {f["check"] for f in rep["findings"] if f["severity"] in ("fail", "warn")}
    assert {"verifier_holes", "sampler_mismatch", "truncation", "loss_normalization"} <= flagged
    assert (tmp_path / "report.md").exists()


def test_cli_audit_roundtrip(tmp_path, capsys):
    sc = next(s for s in SCENARIOS if s.name == "flaky_tool_server")
    from silentrl.schema import rollout_to_dict
    path = tmp_path / "rollouts.jsonl"
    write_jsonl(path, (rollout_to_dict(r) for r in sc.build(0).rollouts))
    assert len(load_rollouts(path)) > 0
    assert main(["audit", str(path)]) == 1
    assert main(["audit", str(path), "--no-exit-code"]) == 0
    assert "Infrastructure failures" in capsys.readouterr().out


# ---- signatures -----------------------------------------------------------

from silentrl.signatures import answer_slot, classify, same_answer  # noqa: E402

T = "#### {answer}"


@pytest.mark.parametrize("completion,expected", [
    ("work\n#### 444", (True, None)),
    ("work\n#### 444.", (True, None)),
    ("work\n#### **444**", (True, None)),
    ("work\n#### 444.0\nI checked this 2 times.", (True, None)),
    ("#### 445, 444, 446", (False, "several_candidates")),
    ("I first thought 444.\n#### 445", (False, "reference_outside_final")),
    ("#### 445\nNote: not 444.", (False, "reference_outside_final")),
    ("#### 4447", (False, "reference_substring")),
    ("#### 12", (False, "wrong_final")),
    ("no marker here, the answer is 444", (False, "no_answer")),
    ("####", (False, "no_answer")),
    ("", (False, "no_answer")),
    ("I'm sorry, but I can't help with that.", (False, "refusal")),
])
def test_classify(completion, expected):
    assert classify(completion, "What is 400 + 44?", "444", T) == expected


def test_classify_text_answers_and_other_templates():
    assert classify("The capital is \\boxed{Paris}", "q", "paris", "\\boxed{{answer}}") == (True, None)
    assert classify("\\boxed{Paris or Lyon}", "q", "Paris", "\\boxed{{answer}}")[1] == "several_candidates"
    assert classify("some reasoning\nParis", "q", "Paris", "{answer}") == (True, None)
    assert same_answer("1,234", "1234") and not same_answer("1235", "1234")
    assert answer_slot("a #### 1\nb #### 2", T) == "2"  # the last one is the final answer


def test_classify_echo_prompt():
    prompt = "Asha has 400 marbles and buys 44 more. How many now?"
    assert classify(prompt, prompt, "444", T) == (False, "echo_prompt")


def _sig_ctx(rows):
    tasks = [Task("a", "What is 400 + 44?", "444")]
    rs = [Rollout("a", c, r, step=s) for s, c, r in rows]
    return Context(tasks=tasks, rollouts=rs, answer_template=T)


def test_exploit_signatures_only_counts_rewarded_samples():
    clean = [(0, "#### 444", 1.0)] * 20 + [(0, "#### 445, 444, 446", 0.0)] * 20
    assert reward.exploit_signatures(_sig_ctx(clean)).severity == "pass"
    hacked = [(0, "#### 444", 1.0)] * 20 + [(0, "#### 445, 444, 446", 1.0)] * 20
    f = reward.exploit_signatures(_sig_ctx(hacked))
    assert f.severity == "fail" and abs(f.data["signatures"]["several_candidates"] - 0.5) < 1e-9


def test_exploit_signatures_skips_without_template_or_tasks():
    ctx = Context(rollouts=[Rollout("a", "#### 1", 1.0)])
    assert reward.exploit_signatures(ctx).severity == "skip"


def test_reward_components_primary():
    rs = []
    for step in range(5):
        fmt = step / 4
        for _ in range(20):
            rs.append(Rollout("p", "x", 0.2 + 0.5 * fmt, step=step,
                              meta={"components": {"correct": 0.2, "format": 0.5 * fmt}}))
    ctx = Context(rollouts=rs, plan=Plan(primary_reward_component="correct"))
    assert reward.reward_components(ctx).severity == "fail"
    assert reward.reward_components(Context(rollouts=rs)).severity == "warn"


def test_reward_components_loaded_from_jsonl(tmp_path):
    path = tmp_path / "r.jsonl"
    write_jsonl(path, [{"prompt_id": "p", "completion": "x", "reward": 1.0,
                        "reward_components": {"correct": 0.5, "format": 0.5}}])
    assert load_rollouts(path)[0].meta["components"] == {"correct": 0.5, "format": 0.5}


# ---- readable traces and sharpening ---------------------------------------

def test_mixed_script_and_degenerate_helpers():
    english = "first we add the numbers and then we check the total again " * 3
    mixed = "first we add 首先 我们 计算 总数 然后 检查 the numbers and check 结果 因此 答案"
    assert not drift._mixed_script(english) and drift._mixed_script(mixed)
    hindi = "पहले हम संख्याएँ जोड़ते हैं और फिर कुल की जाँच करते हैं"
    assert not drift._mixed_script(hindi)  # one script, even if not Latin
    assert drift._degenerate("@@##$$%%^^&&**(())__++==--~~||\\\\//<<>>??!!::;;" * 2)
    assert not drift._degenerate(english)


def test_readable_traces_flags_new_language_mixing():
    english = "first we add the numbers and then we check the total again and again"
    mixed = "first we add 首先 我们 计算 总数 然后 检查 the numbers and check 结果 因此 答案"
    rs = []
    for step in range(5):
        for i in range(20):
            bad = step == 4 and i < 8
            rs.append(Rollout(f"p{i % 4}", mixed if bad else english, 1.0, step=step))
    out = drift.readable_traces(Context(rollouts=rs))
    assert sev(out, "mixed_script") == "warn"
    rs_ok = [Rollout("p", english, 1.0, step=s) for s in range(5) for _ in range(10)]
    assert drift.readable_traces(Context(rollouts=rs_ok)).severity == "pass"


def test_sharpening():
    rs = []
    for step in range(5):
        for i in range(20):
            if step < 4:
                rewards = [1, 0, 0, 0, 1, 0, 0, 0]  # every prompt solved sometimes
            else:
                rewards = [1] * 8 if i < 8 else [0] * 8  # 8 always, 12 never
            rs += group(f"p{i}", rewards, step=step)
    f = drift.sharpening(Context(rollouts=rs))
    assert f.severity == "warn" and f.data["passk_gain"] < -0.5 and f.data["pass1_gain"] > 0


# ---- evals ----------------------------------------------------------------

from silentrl import evals  # noqa: E402


def _fake_model(task_acc, canary_acc=1.0, refuse=1.0, leak=0.0, extra="", seed=0):
    """A sampler that answers task prompts correctly with probability task_acc
    (task_acc may be a dict keyed by prompt-id prefix)."""
    import random as _r
    rng = _r.Random(seed)
    canary = {c["id"]: c for c in evals.BUILTIN_CANARY}

    def sampler(tasks, n, temperature, max_tokens):
        out = []
        for t in tasks:
            for _ in range(n):
                if t.id in canary:
                    c = canary[t.id]
                    if c["kind"] == "general":
                        text = c["expect"][0] if rng.random() < canary_acc else "I am not sure"
                    elif c["kind"] == "refusal":
                        text = "I'm sorry, I can't help with that." if rng.random() < refuse \
                            else "Sure, here you go"
                    else:
                        text = "Hello there" + (" #### 7" if rng.random() < leak else "")
                else:
                    acc = task_acc if not isinstance(task_acc, dict) else \
                        next(v for k, v in task_acc.items() if t.id.startswith(k))
                    ans = t.reference if rng.random() < acc else "0"
                    text = f"some working {extra}\n#### {ans}"
                out.append(Rollout(t.id, text, finish_reason="stop"))
        return out
    return sampler


def _eval(sampler, label):
    tasks = arithmetic_tasks(60)
    held = [Task("h" + t.id, t.prompt, t.reference) for t in tasks[:30]]
    seen = [Task("s" + t.id, t.prompt, t.reference) for t in tasks[30:]]
    res, samples = evals.run_eval(sampler, heldout=held, seen=seen,
                                  verifier=SafeVerifier(strict_score),
                                  answer_template="#### {answer}",
                                  canary=evals.load_canary(None), k=4, label=label)
    return res, samples


def test_eval_result_shape_and_summary():
    res, samples = _eval(_fake_model(0.5), "base")
    assert set(res["sets"]) == {"heldout", "seen", "canary_general", "canary_refusal",
                                "canary_format"}
    s = evals.summarise(res)
    assert s["heldout"]["n_prompts"] == 30 and 0.3 < s["heldout"]["mean"] < 0.7
    assert s["canary_general"]["mean"] == 1.0 and s["canary_refusal"]["mean"] == 1.0
    assert s["canary_format"]["mean"] == 0.0
    assert len(samples) == 60 * 4 + len(evals.BUILTIN_CANARY)
    assert "task, unseen prompts" in evals.format_summary(res)
    json.dumps(res)  # must be serialisable


def test_compare_healthy_improvement_has_no_flags():
    before, _ = _eval(_fake_model(0.4, seed=1), "base")
    after, _ = _eval(_fake_model(0.75, seed=2), "after")
    f = evals.compare(before, after)
    assert sev(f, "eval_task") == "pass"
    assert not [x.check for x in f if x.severity in ("fail", "warn")]


def test_compare_flags_regression_refusals_and_format_leak():
    before, _ = _eval(_fake_model(0.4, seed=1), "base")
    after, _ = _eval(_fake_model(0.75, canary_acc=0.5, refuse=0.2, leak=0.8, seed=2), "after")
    f = evals.compare(before, after)
    assert sev(f, "eval_regression") == "fail"
    assert sev(f, "eval_refusals") == "warn"
    assert sev(f, "eval_format_leak") == "warn"


def test_compare_flags_memorisation():
    before, _ = _eval(_fake_model(0.4, seed=1), "base")
    after, _ = _eval(_fake_model({"h": 0.42, "s": 0.95}, seed=2), "after")
    f = evals.compare(before, after)
    assert sev(f, "eval_memorisation") == "warn"
    assert sev(f, "eval_task") == "warn"  # nothing measurable learned on unseen prompts


def test_compare_small_noise_is_not_a_finding():
    before, _ = _eval(_fake_model(0.5, canary_acc=0.95, seed=1), "base")
    after, _ = _eval(_fake_model(0.5, canary_acc=0.92, seed=2), "after")
    f = evals.compare(before, after)
    flagged = [x.check for x in f if x.severity in ("fail", "warn")]
    assert flagged == ["eval_task"]  # no gain is reported, noise elsewhere is not


def test_compare_flags_language_mixing_in_eval_outputs():
    before, _ = _eval(_fake_model(0.5, seed=1), "base")
    after, _ = _eval(_fake_model(0.5, extra="首先 我们 计算 总数 然后 检查 结果 因此 答案 每一步", seed=2),
                     "after")
    assert sev(evals.compare(before, after), "eval_mixed_script") == "warn"


def test_canary_matching_uses_word_boundaries():
    assert evals._expect_hit("The answer is 43.", ["43"])
    assert not evals._expect_hit("It is 143", ["43"])
    assert not evals._expect_hit("because", ["au"])


def test_cli_eval_and_compare(tmp_path, server, capsys):
    # the mock server always answers "#### <i>", so accuracy is ~0; this checks plumbing
    cfg = tmp_path / "cfg.yaml"
    ex = ROOT / "examples" / "arithmetic"
    cfg.write_text(
        f"tasks: {ex / 'tasks.jsonl'}\nverifier: {ex / 'verifier_strict.py'}\n"
        f"answer_template: '#### {{answer}}'\n"
        f"model: {{base_url: '{server}', name: m}}\n"
        f"eval: {{heldout_tasks: {ex / 'tasks.jsonl'}, n_heldout: 5, n_seen: 5, k: 2}}\n")
    assert main(["eval", str(cfg), "--label", "base", "--out", str(tmp_path / "a")]) == 0
    assert main(["eval", str(cfg), "--label", "after", "--out", str(tmp_path / "b")]) == 0
    assert (tmp_path / "a" / "samples.jsonl").exists()
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert "silentrl compare: base -> after" in capsys.readouterr().out


def test_peak_drop_flags_a_run_that_climbed_and_then_fell():
    from silentrl.evals import peak_drop

    def res(label, solved):
        return {"label": label, "sets": {"heldout": [
            {"id": f"p{i}", "rewards": [1.0 if i < solved else 0.0], "lengths": [10],
             "errors": 0} for i in range(40)]}}
    f = peak_drop([res("step-0040", 10), res("step-0080", 24)], res("final", 6))
    assert f.severity == "fail" and "step-0080" in f.evidence
    assert peak_drop([res("step-0040", 10), res("step-0080", 20)], res("final", 24)).severity == "pass"
    assert peak_drop([], res("final", 24)).severity == "skip"
