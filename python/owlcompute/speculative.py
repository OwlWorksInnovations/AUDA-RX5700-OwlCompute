"""Lossless greedy speculative decoding for OwlCompute GGUF models.

Supports two drafters:
- NgramDrafter: zero-VRAM prompt/history suffix N-gram lookup (great for code, structured
  output, Q&A quoting, JSON, repetitive formatting).
- DraftModelDrafter: smaller/faster GGUF model (e.g. Qwen2.5-0.5B drafting for Qwen3-8B or
  Qwen2.5-1.5B) sharing the same tokenizer/vocabulary.

Both drafters verify candidate batches through C++ `verify_batch` (and snapshot/restore
recurrent DeltaNet state on Qwen3.5 hybrid models) for exact greedy equivalence.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


class NgramDrafter:
    """Zero-VRAM prompt/history suffix N-gram lookup drafter."""

    def __init__(self, max_n: int = 4, min_n: int = 1):
        self.max_n = int(max_n)
        self.min_n = int(min_n)

    def propose(self, history: Sequence[int], k: int) -> List[int]:
        n_hist = len(history)
        top_n = min(self.max_n, n_hist - 1)
        for n in range(top_n, self.min_n - 1, -1):
            pat = history[n_hist - n:]
            # Search backwards so the most recent matching context wins
            for idx in range(n_hist - n - 1, -1, -1):
                if history[idx:idx + n] == pat:
                    start = idx + n
                    end = min(n_hist, start + k)
                    if end > start:
                        return list(history[start:end])
        return []


class DraftModelDrafter:
    """Smaller GGUF draft model proposing k greedy continuation tokens."""

    def __init__(self, draft_model):
        self.model = draft_model
        self.reset()

    def reset(self) -> None:
        self.model.reset_cache()
        self.committed_pos = 0
        self.last_accepted_prefix = 0
        self.last_draft_len = 0

    def notify_accept(self, accepted: int) -> None:
        self.last_accepted_prefix = accepted

    def propose(self, history: Sequence[int], k: int) -> List[int]:
        if k <= 0:
            return []
        m = self.model
        runner = getattr(m, "_runner", None)
        is_q35 = runner is not None and hasattr(runner, "restore_state")

        if self.committed_pos > 0:
            kept = min(self.last_accepted_prefix, max(0, self.last_draft_len - 1))
            if is_q35 and self.last_draft_len > 1 and kept < self.last_draft_len - 1:
                runner.restore_state()
                m.pos = self.committed_pos
            else:
                m.pos = self.committed_pos + kept

        missing = list(history[m.pos:])
        if not missing:
            return []
        if len(missing) == 1 and runner is not None and not getattr(m, "_has_lora", False):
            d0 = runner.verify_batch(missing, m.pos)[0]
            m.pos += 1
        else:
            d0 = int(np.argmax(m.forward(missing)))

        self.committed_pos = m.pos
        if k == 1 or m.pos >= m.max_seq - 1:
            self.last_draft_len = 1
            return [d0]

        steps = min(k - 1, m.max_seq - m.pos)
        if is_q35:
            runner.snapshot_state()
        rest = m.decode_greedy_batch(d0, steps)
        draft = [d0] + rest
        self.last_draft_len = len(draft)
        return draft


def _runner_verify_batch(model, batch: List[int], pos0: int) -> List[int]:
    runner = getattr(model, "_runner", None)
    if runner is not None and not getattr(model, "_has_lora", False):
        return runner.verify_batch(batch, pos0)
    raise RuntimeError("Speculative batch verification requires fast C++ GGUFRunner")


def generate_speculative(
    model,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 128,
    drafter=None,
    draft_len: int = 5,
    stop_ids: Optional[Sequence[int]] = None,
    on_token: Optional[Callable[[int], None]] = None,
) -> Tuple[List[int], Dict[str, float]]:
    """Greedy speculative decoding with exact target verification.

    Returns (new_ids, stats) where stats contains prefill_tok_s, decode_tok_s,
    drafted, accepted, steps, and acceptance_rate.
    """
    if drafter is None:
        drafter = NgramDrafter()
    elif hasattr(drafter, "reset"):
        drafter.reset()

    model.reset_cache()
    stops = set(stop_ids) if stop_ids is not None else {model.eos_id}
    t0 = time.perf_counter()
    logits = model.forward(prompt_ids)
    t_pre = time.perf_counter() - t0

    out: List[int] = []
    history = list(prompt_ids)
    cur_tok = int(np.argmax(logits))
    t_dec0 = time.perf_counter()

    if cur_tok in stops or max_new_tokens <= 0:
        return out, {
            "prefill_tok_s": len(prompt_ids) / max(t_pre, 1e-9),
            "decode_tok_s": 0.0,
            "drafted": 0,
            "accepted": 0,
            "steps": 0,
            "acceptance_rate": 0.0,
        }

    out.append(cur_tok)
    history.append(cur_tok)
    if on_token is not None:
        on_token(cur_tok)

    runner = getattr(model, "_runner", None)
    is_q35 = runner is not None and hasattr(runner, "snapshot_state")
    drafted_total = 0
    accepted_total = 0
    steps = 0

    while len(out) < max_new_tokens and model.pos < model.max_seq - 1:
        remaining = min(draft_len, max_new_tokens - len(out), model.max_seq - model.pos - 1)
        if remaining <= 0:
            break
        draft = drafter.propose(history, remaining)
        # Verify batch: [cur_tok] + draft (at least 1 token, at most remaining + 1)
        if not draft or runner is None or getattr(model, "_has_lora", False):
            # Single standard decode step when no draft tokens exist
            nxt = model.decode_greedy(cur_tok)
            steps += 1
            if hasattr(drafter, "notify_accept"):
                drafter.notify_accept(0)
            if nxt in stops:
                break
            out.append(nxt)
            history.append(nxt)
            cur_tok = nxt
            if on_token is not None:
                on_token(nxt)
            continue

        # Clamp batch to max_seq
        max_draft = min(len(draft), model.max_seq - model.pos - 1, max_new_tokens - len(out))
        if max_draft <= 0:
            break
        draft = draft[:max_draft]
        batch = [cur_tok] + draft
        pos0 = model.pos

        if is_q35:
            runner.snapshot_state()

        preds = runner.verify_batch(batch, pos0)
        steps += 1
        drafted_total += len(draft)

        # Accept matching prefix draft[0..a-1], plus bonus token preds[a]
        accepted = 0
        for j, d_tok in enumerate(draft):
            if d_tok == preds[j]:
                accepted += 1
            else:
                break
        accepted_total += accepted
        bonus = preds[accepted]

        if is_q35 and accepted < len(draft):
            runner.restore_state()
            runner.advance_state(batch[:accepted + 1], pos0)

        model.pos = pos0 + accepted + 1
        if hasattr(drafter, "notify_accept"):
            drafter.notify_accept(accepted)

        # Emit accepted draft tokens + bonus (stopping immediately on any stop token)
        hit_stop = False
        for tok in draft[:accepted] + [bonus]:
            if tok in stops:
                hit_stop = True
                break
            out.append(tok)
            history.append(tok)
            cur_tok = tok
            if on_token is not None:
                on_token(tok)
            if len(out) >= max_new_tokens:
                break
        if hit_stop:
            break

    t_dec = time.perf_counter() - t_dec0
    stats = {
        "prefill_tok_s": len(prompt_ids) / max(t_pre, 1e-9),
        "decode_tok_s": max(len(out) - 1, 1) / max(t_dec, 1e-9),
        "drafted": drafted_total,
        "accepted": accepted_total,
        "steps": steps,
        "acceptance_rate": (accepted_total / drafted_total) if drafted_total > 0 else 0.0,
    }
    return out, stats
