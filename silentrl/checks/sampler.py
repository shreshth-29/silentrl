"""Plan lint: settings that make the gradient wrong while training runs."""
from __future__ import annotations

from ..findings import Context, Finding, skip

CAT = "gradient"


def sampler_mismatch(ctx: Context):
    """The trainer recomputes log-probs from the plain softmax at its own
    temperature. Any extra sampling filter in the inference engine means the
    samples came from a different distribution than the one being optimised.
    """
    gc = ctx.plan.generation_config or {}
    if not gc:
        return skip("sampler_mismatch", CAT, "Sampling settings match the trainer",
                    "plan.generation_config (what the inference engine samples with)")
    problems = []
    rp = gc.get("repetition_penalty")
    if rp is not None and abs(float(rp) - 1.0) > 1e-6:
        problems.append(f"repetition_penalty={rp}")
    tk = gc.get("top_k")
    if tk not in (None, 0, -1):
        problems.append(f"top_k={tk}")
    tp = gc.get("top_p")
    if tp is not None and float(tp) < 1.0:
        problems.append(f"top_p={tp}")
    for k in ("typical_p", "min_p", "frequency_penalty", "presence_penalty", "no_repeat_ngram_size"):
        v = gc.get(k)
        if v is None:
            continue
        neutral = 1.0 if k == "typical_p" else 0
        if float(v) != float(neutral):
            problems.append(f"{k}={v}")
    t_gen, t_plan = gc.get("temperature"), ctx.plan.temperature
    if t_gen is not None and t_plan is not None and abs(float(t_gen) - float(t_plan)) > 1e-6:
        problems.append(f"temperature={t_gen} while the plan assumes {t_plan}")
    if gc.get("do_sample") is False:
        problems.append("do_sample=false (greedy rollouts have no exploration)")
    if problems:
        return Finding(
            "sampler_mismatch", CAT, "fail",
            "Rollouts are sampled from a different distribution than the one trained",
            "The inference engine uses " + ", ".join(problems) + ". The trainer's "
            "log-probs assume plain sampling from the softmax, so the importance "
            "ratio and the policy gradient are biased on every token.",
            "Reset these to neutral for rollouts (repetition_penalty 1.0, top_k off, "
            "top_p 1.0, same temperature as the trainer), or store the sampler's own "
            "log-probs and importance-correct. Model repos often ship non-neutral "
            "defaults in generation_config.json.",
            {"problems": problems},
        )
    return Finding("sampler_mismatch", CAT, "pass", "Sampling settings are neutral",
                   "No filter or penalty that would change the sampling distribution.")


def loss_normalization(ctx: Context):
    ln = ctx.plan.loss_normalization
    if ln is None:
        return skip("loss_normalization", CAT, "Loss normalisation across lengths",
                    "plan.loss_normalization")
    if ln == "per_sequence":
        return Finding(
            "loss_normalization", CAT, "warn",
            "Each response's loss is divided by its own length",
            "plan.loss_normalization is per_sequence. A 1000-token wrong answer is "
            "pushed down ten times less per token than a 100-token one.",
            "Use a constant normaliser (Dr. GRPO) or a token-level mean over the "
            "batch (DAPO). Watch the length of wrong answers either way.",
        )
    return Finding("loss_normalization", CAT, "pass", "Loss normalisation has no length bias",
                   f"plan.loss_normalization is {ln}.")


def std_with_learned_reward(ctx: Context):
    p = ctx.plan
    if p.advantage_std_norm is True and p.reward_type in ("judge", "rm"):
        return Finding(
            "std_with_learned_reward", CAT, "warn",
            "Std-normalised advantages on top of a noisy learned reward",
            f"plan.advantage_std_norm is true and reward_type is {p.reward_type}. "
            "Scores like 7.02, 7.00, 7.01, 6.99 become advantages of about plus or "
            "minus 1.3, so judge noise is treated as signal.",
            "Drop the division by the std, or average several judge calls.",
        )
    return None


def chat_template(ctx: Context):
    a, b = ctx.plan.rollout_chat_template, ctx.plan.trainer_chat_template
    if a is None or b is None:
        return skip("chat_template", CAT, "Same chat template for rollouts and training",
                    "plan.rollout_chat_template and plan.trainer_chat_template")
    if a.strip() != b.strip():
        return Finding(
            "chat_template", CAT, "fail",
            "Rollouts and training use different chat templates",
            "The two template strings differ. The trainer scores the sampled tokens "
            "under a different prefix than the one they were generated from.",
            "Build both from the same tokenizer.apply_chat_template call, including "
            "the system prompt and the generation prompt.",
        )
    return Finding("chat_template", CAT, "pass", "Chat templates match")


def kl_and_clip(ctx: Context):
    p = ctx.plan
    out = []
    if p.kl_coef == 0 and p.reward_type in ("judge", "rm"):
        out.append(Finding(
            "kl_anchor", "drift", "warn", "No KL anchor with a learned reward",
            "plan.kl_coef is 0 and the reward comes from a learned model, which is "
            "only reliable near the outputs it was trained on.",
            "Add a KL term to the reference policy or stop early on a held-out check.",
        ))
    if p.clip_eps is not None and p.updates_per_batch == 1:
        out.append(Finding(
            "clip_inactive", CAT, "info", "The PPO clip does nothing in this setup",
            "With one update per rollout batch the ratio is exactly 1, so the clip "
            "never binds. Step size is controlled only by the learning rate.",
        ))
    return out or None


CHECKS = [sampler_mismatch, loss_normalization, std_with_learned_reward, chat_template, kl_and_clip]
