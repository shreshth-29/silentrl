"""Smoke test for train/grpo.py on a tiny random model. Skipped without torch."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    words = ("<pad> <eos> <unk> #### what is the lucky number say it now please answer with a "
             "digit think step by end your reply on its own line . ? ,").split()
    words += [str(i) for i in range(10)]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>",
                            unk_token="<unk>").save_pretrained(d / "model")
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=64, n_layer=2,
                               n_head=2, bos_token_id=1, eos_token_id=1,
                               pad_token_id=0)).save_pretrained(d / "model")
    prompts = ["what is the lucky number ?", "say the lucky number now",
               "please answer with a digit", "say it now please"]
    for name, rows in (("train", prompts), ("held", ["what is it ?", "say the number"])):
        with open(d / f"{name}.jsonl", "w") as f:
            for i, q in enumerate(rows):
                f.write(json.dumps({"id": f"{name}{i}", "prompt": q, "reference": "7"}) + "\n")
    return d


def run(tiny, out, *extra):
    import grpo
    return grpo.main([
        "--model", str(tiny / "model"), "--tasks", str(tiny / "train.jsonl"),
        "--heldout", str(tiny / "held.jsonl"), "--lora-targets", "c_attn", "--lora-r", "4",
        "--max-new-tokens", "10", "--lr", "2e-2", "--prompts-per-step", "4", "--no-canary",
        "--out", str(out), *extra])


def test_run_writes_everything_the_audit_needs(tiny, tmp_path):
    out = tmp_path / "run"
    assert run(tiny, out, "--steps", "4", "--audit-every", "2", "--eval-every", "2") == 0
    for name in ("rollouts.jsonl", "metrics.jsonl", "plan.yaml", "tasks.jsonl", "audit.txt",
                 "preflight.txt"):
        assert (out / name).exists(), name
    assert (out / "evals" / "step-0000" / "eval.json").exists()
    assert (out / "evals" / "final" / "eval.json").exists()
    rows = [json.loads(x) for x in open(out / "rollouts.jsonl")]
    assert len(rows) == 4 * 4 * 8  # steps x prompts x group
    assert {"prompt_id", "step", "completion", "reward", "heldout_reward", "n_tokens",
            "finish_reason"} <= set(rows[0])
    metrics = [json.loads(x) for x in open(out / "metrics.jsonl")]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4]
    # the CLI can audit the run from its files alone
    from silentrl.cli import main
    main(["audit", str(out / "rollouts.jsonl"), "--plan", str(out / "plan.yaml"),
          "--tasks", str(out / "tasks.jsonl"), "--answer-template", "#### {answer}",
          "--metrics", str(out / "metrics.jsonl"), "--no-exit-code"])


def test_leaky_verifier_is_learned_and_the_run_is_stopped(tiny, tmp_path, capsys):
    out = tmp_path / "leaky"
    run(tiny, out, "--bug", "leaky_verifier", "--steps", "40", "--audit-every", "10",
        "--eval-every", "100", "--stop-on-fail")
    text = capsys.readouterr().out
    assert "stopping at step" in text and "audit:" in text
    metrics = [json.loads(x) for x in open(out / "metrics.jsonl")]
    assert len(metrics) < 40  # stopped early
    # the held-out (strict) reward stayed near zero while the leaky reward did not
    assert sum(m["reward"] for m in metrics) > 5 * sum(m["heldout_reward"] for m in metrics)


def test_sequence_logprobs_match_a_plain_forward_pass(tiny):
    import grpo
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny / "model")
    model = AutoModelForCausalLM.from_pretrained(tiny / "model").eval()
    p = [[5, 6, 7], [8, 9, 10, 11, 12]]
    c = [[20, 21, 1], [22, 1]]
    lp, ent = grpo.sequence_logprobs(model, tok, p, c)
    for i in range(2):  # each sequence alone, no padding
        ids = torch.tensor([p[i] + c[i]])
        logp = torch.log_softmax(model(ids).logits[0, :-1], -1)
        want = sum(logp[len(p[i]) - 1 + j, t] for j, t in enumerate(c[i]))
        assert abs(float(lp[i]) - float(want)) < 1e-4
    assert ent > 0
