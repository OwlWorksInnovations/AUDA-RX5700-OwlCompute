"""JSONL LoRA adapter evaluation engine (parse rate, field accuracy, confusion tables)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def extract_json(text: str) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Parse JSON object from reply; returns (dict_or_none, strict_exact_json)."""
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # Fallback: strip markdown fences or find first {...} block.
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, False
        except Exception:
            pass
    return None, False


def infer_fields(rows: Sequence[Dict[str, Any]], text_field: Optional[str] = None) -> List[str]:
    """Infer categorical/eval JSON keys from expected assistant turns."""
    counts: Dict[str, int] = {}
    samples: Dict[str, List[Any]] = {}
    for r in rows[:20]:
        msgs = r.get("messages", [])
        if not msgs:
            continue
        obj, _ = extract_json(msgs[-1]["content"])
        if obj is None:
            continue
        for k, v in obj.items():
            counts[k] = counts.get(k, 0) + 1
            samples.setdefault(k, []).append(v)
    if not counts:
        return []
    fields = []
    for k, n in counts.items():
        if text_field and k == text_field:
            continue
        vals = samples[k]
        # Skip prose keys (like "say" with long multi-word strings) when inferring label fields.
        if all(isinstance(v, str) and len(v.split()) > 3 for v in vals):
            continue
        if n >= max(1, len(rows[:20]) // 2):
            fields.append(k)
    return fields


@dataclass
class ExampleResult:
    index: int
    player_preview: str
    expected_raw: str
    got_raw: str
    json_ok: bool
    strict_json_ok: bool
    expected_fields: Dict[str, str]
    got_fields: Dict[str, str]
    field_matches: Dict[str, bool]
    word_count: int
    expected_word_count: int
    tokens: int
    elapsed_s: float


@dataclass
class EvalReport:
    results: List[ExampleResult]
    fields: List[str]
    parse_rate: float
    strict_parse_rate: float
    field_accuracy: Dict[str, float]
    mean_field_accuracy: float
    avg_words: float
    expected_avg_words: float
    confusions: Dict[str, Dict[str, Dict[str, int]]]
    total_tokens: int
    total_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_examples": len(self.results),
            "fields": self.fields,
            "parse_rate": self.parse_rate,
            "strict_parse_rate": self.strict_parse_rate,
            "field_accuracy": self.field_accuracy,
            "mean_field_accuracy": self.mean_field_accuracy,
            "avg_words": self.avg_words,
            "expected_avg_words": self.expected_avg_words,
            "confusions": self.confusions,
            "total_tokens": self.total_tokens,
            "total_s": self.total_s,
            "examples": [
                {
                    "index": r.index,
                    "player": r.player_preview,
                    "expected": r.expected_raw,
                    "got": r.got_raw,
                    "json_ok": r.json_ok,
                    "strict_json_ok": r.strict_json_ok,
                    "field_matches": r.field_matches,
                    "word_count": r.word_count,
                    "tokens": r.tokens,
                    "elapsed_s": r.elapsed_s,
                }
                for r in self.results
            ],
        }


def _norm_label(v: Any) -> str:
    if v is None:
        return "<missing>"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _reply_words(raw: str, parsed: Optional[Dict[str, Any]], text_field: Optional[str]) -> int:
    if parsed is not None:
        if text_field and text_field in parsed and isinstance(parsed[text_field], str):
            return len(parsed[text_field].split())
        if "say" in parsed and isinstance(parsed["say"], str):
            return len(parsed["say"].split())
    return len(raw.split())


def evaluate_rows(
    generate_fn: Callable[[Sequence[int]], List[int]],
    tokenizer,
    rows: Sequence[Dict[str, Any]],
    fields: Sequence[str],
    text_field: Optional[str] = None,
    constraint=None,
    on_step: Optional[Callable[[ExampleResult, int], None]] = None,
) -> EvalReport:
    """Evaluate a JSONL list of chat-`messages` rows using `generate_fn(prompt_ids) -> out_ids`."""
    results: List[ExampleResult] = []
    confusions: Dict[str, Dict[str, Dict[str, int]]] = {f: {} for f in fields}
    field_hits: Dict[str, int] = {f: 0 for f in fields}
    field_totals: Dict[str, int] = {f: 0 for f in fields}
    t_start = time.perf_counter()

    for idx, row in enumerate(rows):
        msgs = row["messages"]
        prompt_ids = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=True, add_generation_prompt=True
        )
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids["input_ids"])

        if constraint is not None:
            constraint.reset()

        t0 = time.perf_counter()
        out_ids = generate_fn(prompt_ids)
        dt = time.perf_counter() - t0

        got_raw = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
        exp_raw = str(msgs[-1]["content"]).strip()
        got_obj, strict_ok = extract_json(got_raw)
        exp_obj, _ = extract_json(exp_raw)
        json_ok = got_obj is not None

        exp_fields: Dict[str, str] = {}
        got_fields: Dict[str, str] = {}
        matches: Dict[str, bool] = {}

        for f in fields:
            ev = _norm_label(exp_obj.get(f) if exp_obj is not None else None)
            gv = "<unparsed>" if got_obj is None else _norm_label(got_obj.get(f))
            exp_fields[f] = ev
            got_fields[f] = gv
            ok = (got_obj is not None and f in got_obj and ev == gv)
            matches[f] = ok
            if exp_obj is not None and f in exp_obj:
                field_totals[f] += 1
                if ok:
                    field_hits[f] += 1
                row_map = confusions[f].setdefault(ev, {})
                row_map[gv] = row_map.get(gv, 0) + 1

        wc = _reply_words(got_raw, got_obj, text_field)
        exp_wc = _reply_words(exp_raw, exp_obj, text_field)
        player_txt = str(msgs[-2]["content"]).replace("\n", " ")
        if len(player_txt) > 68:
            player_txt = player_txt[:65] + "..."

        res = ExampleResult(
            index=idx,
            player_preview=player_txt,
            expected_raw=exp_raw,
            got_raw=got_raw,
            json_ok=json_ok,
            strict_json_ok=strict_ok,
            expected_fields=exp_fields,
            got_fields=got_fields,
            field_matches=matches,
            word_count=wc,
            expected_word_count=exp_wc,
            tokens=len(out_ids),
            elapsed_s=dt,
        )
        results.append(res)
        if on_step is not None:
            on_step(res, len(rows))

    total_s = time.perf_counter() - t_start
    n = max(1, len(results))
    parse_rate = sum(1 for r in results if r.json_ok) / n
    strict_rate = sum(1 for r in results if r.strict_json_ok) / n
    f_acc = {f: (field_hits[f] / max(1, field_totals[f])) for f in fields}
    mean_acc = sum(f_acc.values()) / len(f_acc) if f_acc else parse_rate
    avg_words = sum(r.word_count for r in results) / n
    exp_avg_words = sum(r.expected_word_count for r in results) / n
    tot_tok = sum(r.tokens for r in results)

    return EvalReport(
        results=results,
        fields=list(fields),
        parse_rate=parse_rate,
        strict_parse_rate=strict_rate,
        field_accuracy=f_acc,
        mean_field_accuracy=mean_acc,
        avg_words=avg_words,
        expected_avg_words=exp_avg_words,
        confusions=confusions,
        total_tokens=tot_tok,
        total_s=total_s,
    )


def format_confusion(field_name: str, matrix: Dict[str, Dict[str, int]]) -> str:
    if not matrix:
        return ""
    exp_labels = sorted(matrix.keys())
    pred_set = set(exp_labels)
    for row in matrix.values():
        pred_set.update(row.keys())
    pred_labels = sorted(pred_set)
    w = max([len(x) for x in pred_labels + exp_labels] + [6]) + 1
    lines = [f"  Confusion [{field_name}] (rows=expected, cols=predicted):"]
    hdr = " " * (w + 2) + "".join(f"{p:>{w}}" for p in pred_labels)
    lines.append(hdr)
    for ev in exp_labels:
        row = matrix[ev]
        cells = "".join(f"{row.get(pv, 0):>{w}d}" for pv in pred_labels)
        lines.append(f"  {ev:>{w}}" + cells)
    return "\n".join(lines)


def format_report(report: EvalReport, title: str = "Eval", verbose: bool = False) -> str:
    lines: List[str] = []
    n = len(report.results)
    tok_s = report.total_tokens / max(report.total_s, 1e-9)
    lines.append(
        f"=== {title} ({n} examples, {report.total_s:.2f}s, {tok_s:.1f} tok/s) ==="
    )
    if verbose:
        for r in report.results:
            status = "JSON" if r.json_ok else "BAD "
            fld_s = " ".join(
                f"{f}:{'OK' if r.field_matches[f] else r.expected_fields[f]+'->'+r.got_fields[f]}"
                for f in report.fields
            )
            lines.append(
                f"  [{r.index:02d}] {status} w={r.word_count:2d} ({r.elapsed_s*1000:5.0f}ms) "
                f"{fld_s} | {r.player_preview}"
            )
            if not all(r.field_matches.values()) or not r.json_ok:
                lines.append(f"       exp: {r.expected_raw}")
                lines.append(f"       got: {r.got_raw}")
    lines.append(
        f"  JSON parse: {report.parse_rate*100:5.1f}% (strict {report.strict_parse_rate*100:5.1f}%)  "
        f"| avg words: {report.avg_words:.1f} (expected {report.expected_avg_words:.1f})"
    )
    if report.fields:
        acc_str = "  ".join(f"{f}={report.field_accuracy[f]*100:5.1f}%" for f in report.fields)
        lines.append(f"  Field accuracy: {acc_str}  | mean={report.mean_field_accuracy*100:5.1f}%")
    for f in report.fields:
        lines.append(format_confusion(f, report.confusions[f]))
    return "\n".join(lines)


def format_comparison(named_reports: Sequence[Tuple[str, EvalReport]]) -> str:
    if not named_reports:
        return ""
    fields = named_reports[0][1].fields
    name_w = max(max(len(n) for n, _ in named_reports), 12) + 2
    lines = ["=== Side-by-Side Comparison ==="]
    hdr = f"{'Adapter':<{name_w}} {'Parse%':>7} {'Words':>7} " + "".join(
        f"{f+'%':>10}" for f in fields
    ) + f" {'Mean%':>8} {'Time':>7}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for name, rep in named_reports:
        row = (
            f"{name:<{name_w}} {rep.parse_rate*100:6.1f}% {rep.avg_words:7.1f} "
            + "".join(f"{rep.field_accuracy[f]*100:9.1f}%" for f in fields)
            + f" {rep.mean_field_accuracy*100:7.1f}% {rep.total_s:6.2f}s"
        )
        lines.append(row)

    if len(named_reports) >= 2 and fields:
        lines.append("")
        lines.append("Per-example differences vs first adapter:")
        base_name, base_rep = named_reports[0]
        n = len(base_rep.results)
        any_diff = False
        for i in range(n):
            b = base_rep.results[i]
            diffs = []
            for name, rep in named_reports[1:]:
                r = rep.results[i]
                if r.field_matches != b.field_matches or r.got_fields != b.got_fields or r.json_ok != b.json_ok:
                    any_diff = True
                    f_str = " ".join(f"{f}={r.got_fields[f]}({'OK' if r.field_matches[f] else 'X'})" for f in fields)
                    diffs.append(f"{name}: {f_str}")
            if diffs:
                exp_s = " ".join(f"{f}={b.expected_fields[f]}" for f in fields)
                bf_s = " ".join(f"{f}={b.got_fields[f]}({'OK' if b.field_matches[f] else 'X'})" for f in fields)
                lines.append(f"  [{i:02d}] exp({exp_s}) | {base_name}: {bf_s} | " + " | ".join(diffs))
        if not any_diff:
            lines.append("  (none — identical field predictions on every example)")
    return "\n".join(lines)
