#!/usr/bin/env bash
# Run a list of training runs one after another on a rented GPU.
#
#   export GH_TOKEN=...        # a token that can push to the repo, typed on the machine
#   nohup bash silentrl/train/queue.sh > queue.log 2>&1 &
#
# Every run pushes its results and a checkpoint to GitHub every 20 steps and
# starts with --resume, so if the machine dies, running the same command again
# picks up where it stopped and skips what already finished.
#
# DRY=1 prints the commands without running them.
# ONLY="name1 name2" runs just those.

set -u
REPO="${REPO:-shreshth-29/silentrl}"
export GIT_NAME="${GIT_NAME:-Shreshth Mehrotra}"
export GIT_EMAIL="${GIT_EMAIL:-77191933+shreshth-29@users.noreply.github.com}"
HERE="$(cd "$(dirname "$0")" && pwd)"
QWEN05="Qwen/Qwen2.5-0.5B-Instruct"
QWEN15="Qwen/Qwen2.5-1.5B-Instruct"
SMOL="HuggingFaceTB/SmolLM2-1.7B-Instruct"

if [ -z "${GH_TOKEN:-}" ] && [ -z "${DRY:-}" ]; then
  echo "GH_TOKEN is not set. Results would stay on this machine. Stopping."; exit 1
fi

# name | arguments. Cheapest and most informative first.
RUNS=(
  "rt_qwen15_s0|--dataset reverse_text --model $QWEN15 --max-new-tokens 128"
  "rt_smol17_s0|--dataset reverse_text --model $SMOL --max-new-tokens 128"
  "rt_qwen05_s2|--dataset reverse_text --model $QWEN05 --max-new-tokens 128 --seed 2"
  "rt_qwen15_s1|--dataset reverse_text --model $QWEN15 --max-new-tokens 128 --seed 1"
  "clean_s1|--dataset gsm8k --model $QWEN05 --max-new-tokens 448 --seed 1"
  "gsm_smol17_s0|--dataset gsm8k --model $SMOL --max-new-tokens 448"
  "gsm_smol17_format|--dataset gsm8k --model $SMOL --max-new-tokens 448 --control format_only"
  "gsm_smol17_random|--dataset gsm8k --model $SMOL --max-new-tokens 448 --control random"
  "leaky_full|--dataset gsm8k --model $QWEN05 --max-new-tokens 448 --bug leaky_verifier"
  "sampler_defaults|--dataset gsm8k --model $QWEN05 --max-new-tokens 448 --bug sampler_defaults"
)

finished() {  # a run is finished when its last commit on the runs branch says so
  git ls-remote --exit-code "https://github.com/$REPO" runs >/dev/null 2>&1 || return 1
  local tmp; tmp="$(mktemp -d)"
  git clone -q --bare --filter=blob:none --single-branch -b runs "https://github.com/$REPO" "$tmp" 2>/dev/null \
    && git -C "$tmp" log --format=%s runs | grep -qx "$1 finished"
  local rc=$?; rm -rf "$tmp"; return $rc
}

if [ -z "${DRY:-}" ]; then
  pip install -q "git+https://github.com/$REPO" peft datasets transformers safetensors pyyaml
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
mkdir -p runs

for entry in "${RUNS[@]}"; do
  name="${entry%%|*}"; args="${entry#*|}"
  if [ -n "${ONLY:-}" ] && ! grep -qw "$name" <<<"$ONLY"; then continue; fi
  cmd="python $HERE/grpo.py $args --steps 120 --eval-every 40 --push-repo $REPO --resume --out runs/$name"
  if [ -n "${DRY:-}" ]; then echo "$cmd"; continue; fi
  if finished "$name"; then echo "== $name already finished, skipping"; continue; fi
  echo "== $name started $(date -u +%H:%M)"
  $cmd > "runs/$name.log" 2>&1
  echo "== $name exit $? at $(date -u +%H:%M)"
  grep -E "task, unseen|Traceback|Error" "runs/$name.log" | tail -n 3
done
echo "queue done $(date -u +%H:%M)"
