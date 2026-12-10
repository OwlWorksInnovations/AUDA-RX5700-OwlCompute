"""Lightweight GBNF & JSON-Schema constrained decoding engine for OwlCompute."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

BUILTIN_JSON_GBNF = r'''
root   ::= ws object ws
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= ([ \t\n\r] ws)?
'''


def _gbnf_quote(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def json_schema_to_gbnf(schema: Dict[str, Any]) -> str:
    """Compile a subset of JSON Schema (object/properties/enum/string/number/int/bool/array) to GBNF."""
    rules: List[str] = []
    seen_counter = 0

    def next_name(prefix: str) -> str:
        nonlocal seen_counter
        seen_counter += 1
        return f"s_{prefix}_{seen_counter}"

    def emit(sch: Dict[str, Any], name_hint: str) -> str:
        if "enum" in sch:
            rname = next_name(name_hint)
            alts = " | ".join(_gbnf_quote(json.dumps(v, ensure_ascii=False)) for v in sch["enum"])
            rules.append(f"{rname} ::= ( {alts} ) ws")
            return rname
        t = sch.get("type", "object" if "properties" in sch else "string")
        if t == "object":
            rname = next_name(name_hint)
            props = sch.get("properties", {})
            if not props:
                return "object"
            items = list(props.items())
            parts = ['"{" ws']
            for idx, (k, vsch) in enumerate(items):
                val_rule = emit(vsch, k)
                key_lit = _gbnf_quote(json.dumps(k, ensure_ascii=False))
                prefix = '"," ws ' if idx > 0 else ""
                parts.append(f'{prefix}{key_lit} ws ":" ws {val_rule}')
            parts.append('"}" ws')
            rules.append(f"{rname} ::= " + " ".join(parts))
            return rname
        if t == "array":
            rname = next_name(name_hint)
            item_rule = emit(sch.get("items", {}), name_hint + "_item")
            rules.append(f'{rname} ::= "[" ws ( {item_rule} ( "," ws {item_rule} )* )? "]" ws')
            return rname
        if t == "integer":
            return "integer"
        if t == "number":
            return "number"
        if t == "boolean":
            return "boolean"
        if t == "null":
            return "nullval"
        return "string"

    root_rule = emit(schema, "root")
    rules.extend([
        f"root ::= ws {root_rule}",
        'value ::= object | array | string | number | boolean | nullval',
        'object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws',
        'array ::= "[" ws ( value ("," ws value)* )? "]" ws',
        'string ::= "\\"" ( [^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) )* "\\"" ws',
        'integer ::= ("-"? ([0-9] | [1-9] [0-9]*)) ws',
        'number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws',
        'boolean ::= ("true" | "false") ws',
        'nullval ::= "null" ws',
        'ws ::= ([ \\t\\n\\r] ws)?',
    ])
    return "\n".join(rules) + "\n"


# ---------------------------------------------------------------------------
# GBNF Parser + Tail-Call-Optimized Character NFA Recognizer
# ---------------------------------------------------------------------------

class _CharPredicate:
    """Matches a single Unicode code point (character class or literal)."""

    def __init__(self, negated: bool, ranges: Sequence[Tuple[int, int]]):
        self.negated = bool(negated)
        self.ranges = tuple(ranges)

    def matches(self, cp: int) -> bool:
        hit = False
        for lo, hi in self.ranges:
            if lo <= cp <= hi:
                hit = True
                break
        return (not hit) if self.negated else hit


def _decode_escape(src: str, pos: int) -> Tuple[str, int]:
    ch = src[pos]
    pos += 1
    simple = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "/": "/",
              "b": "\b", "f": "\f", "]": "]", "[": "[", "-": "-"}
    if ch in simple:
        return simple[ch], pos
    if ch == "x" and pos + 2 <= len(src):
        return chr(int(src[pos:pos + 2], 16)), pos + 2
    if ch == "u" and pos + 4 <= len(src):
        return chr(int(src[pos:pos + 4], 16)), pos + 4
    if ch == "U" and pos + 8 <= len(src):
        return chr(int(src[pos:pos + 8], 16)), pos + 8
    return ch, pos


class GBNFGrammar:
    """Parsed GBNF grammar supporting recursive rules, literals, char classes, *, +, ?."""

    def __init__(self, raw_rules: Dict[str, List[List[Tuple[str, Any]]]], start: str = "root"):
        self.rules = raw_rules
        self.start = start

    @classmethod
    def from_file(cls, path: str | Path, start: str = "root") -> "GBNFGrammar":
        return cls.from_string(Path(path).read_text(encoding="utf-8"), start=start)

    @classmethod
    def from_string(cls, text: str, start: str = "root") -> "GBNFGrammar":
        # Merge lines belonging to each `rule ::= ...` definition.
        rule_texts: Dict[str, str] = {}
        cur_name: Optional[str] = None
        cur_buf: List[str] = []
        hdr_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*::=(.*)$")
        for line in text.splitlines():
            # Strip comments outside quotes/brackets naively at `#` when not inside quotes.
            stripped = _strip_comment(line)
            if not stripped.strip():
                continue
            m = hdr_re.match(stripped)
            if m:
                if cur_name is not None:
                    rule_texts[cur_name] = rule_texts.get(cur_name, "") + " " + " ".join(cur_buf)
                cur_name = m.group(1)
                cur_buf = [m.group(2)]
            elif cur_name is not None:
                cur_buf.append(stripped)
        if cur_name is not None:
            rule_texts[cur_name] = rule_texts.get(cur_name, "") + " " + " ".join(cur_buf)

        if start not in rule_texts:
            raise ValueError(f"GBNF grammar missing start rule '{start}'")

        raw_rules: Dict[str, List[List[Tuple[str, Any]]]] = {}
        syn_id = 0

        def new_syn(prefix: str) -> str:
            nonlocal syn_id
            syn_id += 1
            return f"__{prefix}_{syn_id}"

        def parse_alts(s: str, p: int) -> Tuple[List[List[Tuple[str, Any]]], int]:
            alts: List[List[Tuple[str, Any]]] = []
            seq, p = parse_seq(s, p)
            alts.append(seq)
            while p < len(s) and s[p] == "|":
                p += 1
                seq, p = parse_seq(s, p)
                alts.append(seq)
            return alts, p

        def skip_ws(s: str, p: int) -> int:
            while p < len(s) and s[p] in " \t\r\n":
                p += 1
            return p

        def parse_seq(s: str, p: int) -> Tuple[List[Tuple[str, Any]], int]:
            items: List[Tuple[str, Any]] = []
            while True:
                p = skip_ws(s, p)
                if p >= len(s) or s[p] in ("|", ")"):
                    break
                atom, p = parse_atom(s, p)
                p = skip_ws(s, p)
                if p < len(s) and s[p] in ("*", "+", "?"):
                    q = s[p]
                    p += 1
                    sname = new_syn("q")
                    if isinstance(atom, list):
                        # atom is a list of items from (...) group? Wrap or single-item list
                        pass
                    if q == "?":
                        raw_rules[sname] = [list(atom), []]
                    elif q == "*":
                        raw_rules[sname] = [[], list(atom) + [("nt", sname)]]
                    else:  # '+'
                        raw_rules[sname] = [list(atom), list(atom) + [("nt", sname)]]
                    items.append(("nt", sname))
                else:
                    items.extend(atom)
            return items, p

        def parse_atom(s: str, p: int) -> Tuple[List[Tuple[str, Any]], int]:
            p = skip_ws(s, p)
            ch = s[p]
            if ch == '"':
                p += 1
                chars: List[Tuple[str, Any]] = []
                while p < len(s) and s[p] != '"':
                    if s[p] == "\\":
                        c, p = _decode_escape(s, p + 1)
                    else:
                        c = s[p]
                        p += 1
                    cp = ord(c)
                    chars.append(("ch", _CharPredicate(False, [(cp, cp)])))
                if p >= len(s) or s[p] != '"':
                    raise ValueError(f"Unterminated string literal in GBNF near: {s[p-10:p+10]}")
                p += 1
                return chars, p
            if ch == "[":
                p += 1
                neg = False
                if p < len(s) and s[p] == "^":
                    neg = True
                    p += 1
                ranges: List[Tuple[int, int]] = []
                first = True
                while p < len(s) and (s[p] != "]" or first):
                    first = False
                    if s[p] == "\\":
                        c1, p = _decode_escape(s, p + 1)
                    else:
                        c1 = s[p]
                        p += 1
                    cp1 = ord(c1)
                    if p + 1 < len(s) and s[p] == "-" and s[p + 1] != "]":
                        p += 1
                        if s[p] == "\\":
                            c2, p = _decode_escape(s, p + 1)
                        else:
                            c2 = s[p]
                            p += 1
                        ranges.append((cp1, ord(c2)))
                    else:
                        ranges.append((cp1, cp1))
                if p >= len(s) or s[p] != "]":
                    raise ValueError("Unterminated character class in GBNF")
                p += 1
                return [("ch", _CharPredicate(neg, ranges))], p
            if ch == "(":
                p += 1
                sub_alts, p = parse_alts(s, p)
                if p >= len(s) or s[p] != ")":
                    raise ValueError("Unclosed '(' in GBNF")
                p += 1
                if len(sub_alts) == 1:
                    return sub_alts[0], p
                gname = new_syn("g")
                raw_rules[gname] = sub_alts
                return [("nt", gname)], p
            if ch == ".":
                p += 1
                return [("ch", _CharPredicate(True, []))], p
            m = re.match(r"[A-Za-z_][A-Za-z0-9_-]*", s[p:])
            if m:
                name = m.group(0)
                p += len(name)
                return [("nt", name)], p
            raise ValueError(f"Unexpected token in GBNF at pos {p}: {s[p:p+20]!r}")

        for rname, body in rule_texts.items():
            alts, end_p = parse_alts(body, 0)
            if skip_ws(body, end_p) < len(body):
                raise ValueError(f"Trailing text in rule '{rname}': {body[end_p:]!r}")
            raw_rules[rname] = alts

        # Eliminate direct left-recursion (A ::= A alpha | beta) cleanly.
        for rname in list(raw_rules.keys()):
            alts = raw_rules[rname]
            rec = [seq[1:] for seq in alts if seq and seq[0] == ("nt", rname)]
            if rec:
                non_rec = [seq for seq in alts if not (seq and seq[0] == ("nt", rname))]
                tail = new_syn(f"lr_{rname}")
                raw_rules[tail] = [[]] + [seq + [("nt", tail)] for seq in rec]
                raw_rules[rname] = [seq + [("nt", tail)] for seq in non_rec]

        return cls(raw_rules, start=start)


def _strip_comment(line: str) -> str:
    in_q = False
    in_br = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and (in_q or in_br):
            i += 2
            continue
        if c == '"' and not in_br:
            in_q = not in_q
        elif c == "[" and not in_q:
            in_br = True
        elif c == "]" and in_br:
            in_br = False
        elif c == "#" and not in_q and not in_br:
            return line[:i]
        i += 1
    return line


class _GrammarDFAEngine:
    """Lazy NFA-to-DFA state cache with tail-call-optimized continuation stacks."""

    # Cont node is None (root done) or (rule, alt, dot, parent_cont)
    def __init__(self, grammar: GBNFGrammar):
        self.rules = grammar.rules
        self._state_to_id: Dict[FrozenSet[Tuple[str, int, int, Any]], int] = {}
        self._id_to_states: List[FrozenSet[Tuple[str, int, int, Any]]] = []
        self._can_finish: List[bool] = []
        self._transitions: Dict[Tuple[int, int], int] = {}  # (sid, cp) -> next_sid (-1 invalid)
        self._allowed_ascii_cache: Dict[int, Set[int]] = {}

        init_seeds = [(grammar.start, ai, 0, None) for ai in range(len(self.rules[grammar.start]))]
        self.start_sid = self._intern_closure(init_seeds)

    def _closure(self, seeds: Iterable[Tuple[str, int, int, Any]]) -> Tuple[FrozenSet[Tuple[str, int, int, Any]], bool]:
        visited: Set[Tuple[str, int, int, Any]] = set()
        stack = list(seeds)
        active: Set[Tuple[str, int, int, Any]] = set()
        can_finish = False

        while stack:
            item = stack.pop()
            if item in visited:
                continue
            visited.add(item)
            rule, alt, dot, cont = item
            rhs = self.rules[rule][alt]
            if dot >= len(rhs):
                if cont is None:
                    can_finish = True
                else:
                    stack.append(cont)
                continue
            kind, arg = rhs[dot]
            if kind == "nt":
                # Tail-call optimization prevents unbounded stack growth on right-recursion.
                next_cont = cont if (dot + 1 >= len(rhs)) else (rule, alt, dot + 1, cont)
                callee_alts = self.rules.get(arg)
                if callee_alts is None:
                    raise ValueError(f"Undefined GBNF non-terminal: {arg}")
                for calt in range(len(callee_alts)):
                    stack.append((arg, calt, 0, next_cont))
            else:
                active.add(item)

        return frozenset(active), can_finish

    def _intern_closure(self, seeds: Iterable[Tuple[str, int, int, Any]]) -> int:
        closed, can_fin = self._closure(seeds)
        if not closed and not can_fin:
            return -1
        # Key includes can_fin implicitly when active is empty; include marker to be 100% safe.
        key = (closed, can_fin)
        sid = self._state_to_id.get(key)  # type: ignore[arg-type]
        if sid is None:
            sid = len(self._id_to_states)
            self._state_to_id[key] = sid  # type: ignore[assignment]
            self._id_to_states.append(closed)
            self._can_finish.append(can_fin)
        return sid

    def can_finish(self, sid: int) -> bool:
        return sid >= 0 and self._can_finish[sid]

    def step_char(self, sid: int, cp: int) -> int:
        if sid < 0:
            return -1
        cached = self._transitions.get((sid, cp))
        if cached is not None:
            return cached
        seeds = []
        for rule, alt, dot, cont in self._id_to_states[sid]:
            _, pred = self.rules[rule][alt][dot]
            if pred.matches(cp):
                seeds.append((rule, alt, dot + 1, cont))
        nxt = self._intern_closure(seeds) if seeds else -1
        self._transitions[(sid, cp)] = nxt
        return nxt

    def step_str(self, sid: int, text: str) -> int:
        cur = sid
        for ch in text:
            cur = self.step_char(cur, ord(ch))
            if cur < 0:
                return -1
        return cur

    def allowed_first_chars(self, sid: int) -> Optional[Set[str]]:
        """Return set of allowed ASCII chars at `sid`, or None if non-ASCII/negated class allows wide range."""
        if sid < 0:
            return set()
        preds = [self.rules[r][a][d][1] for (r, a, d, _) in self._id_to_states[sid]]
        if any(p.negated or any(hi >= 128 for _, hi in p.ranges) for p in preds):
            return None
        allowed: Set[str] = set()
        for p in preds:
            for lo, hi in p.ranges:
                for cp in range(max(0, lo), min(127, hi) + 1):
                    allowed.add(chr(cp))
        return allowed


class GrammarConstraint:
    """Fast token-level grammar constraint for OwlCompute `generate(..., select_token=...)`."""

    def __init__(self, grammar: GBNFGrammar, tokenizer, vocab_size: int,
                 stop_ids: Sequence[int]):
        self.engine = _GrammarDFAEngine(grammar)
        self.stop_ids = set(int(x) for x in stop_ids)
        self.vocab_size = int(vocab_size)
        self.sid = self.engine.start_sid
        self._rng = np.random.default_rng()

        # Pre-decode token pieces once per constraint instance.
        specials = set(int(x) for x in getattr(tokenizer, "all_special_ids", []))
        self.pieces: List[Optional[str]] = [None] * self.vocab_size
        self.by_first: Dict[str, List[int]] = {}
        self._all_valid_tokens: List[int] = []

        vocab_n = min(self.vocab_size, len(tokenizer))
        decoded = tokenizer.batch_decode(
            [[tid] for tid in range(vocab_n)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        for tid, piece in enumerate(decoded):
            if tid in specials or tid in self.stop_ids:
                continue
            if not piece or "\ufffd" in piece:
                continue
            self.pieces[tid] = piece
            self.by_first.setdefault(piece[0], []).append(tid)
            self._all_valid_tokens.append(tid)

    def reset(self) -> None:
        self.sid = self.engine.start_sid

    def select_token(self, logits: np.ndarray, _out_ids: List[int],
                     temperature: float = 0.0, top_p: float = 0.9) -> int:
        sid = self.sid
        can_fin = self.engine.can_finish(sid)

        if temperature <= 0.0:
            # Fast path: inspect top-K logits descending; accept first valid token.
            for k in (64, 1024):
                k_eff = min(k, len(logits))
                part = np.argpartition(logits, -k_eff)[-k_eff:]
                order = part[np.argsort(-logits[part])]
                for tid in order:
                    t = int(tid)
                    if t in self.stop_ids:
                        if can_fin:
                            return t
                        continue
                    piece = self.pieces[t] if t < self.vocab_size else None
                    if piece is None:
                        continue
                    nsid = self.engine.step_str(sid, piece)
                    if nsid >= 0:
                        self.sid = nsid
                        return t

        # Full fallback over tokens compatible with the active first character(s).
        allowed_ch = self.engine.allowed_first_chars(sid)
        if allowed_ch is None:
            pool = self._all_valid_tokens
        else:
            pool = []
            for ch in allowed_ch:
                lst = self.by_first.get(ch)
                if lst:
                    pool.extend(lst)

        valid_ids: List[int] = []
        valid_logits: List[float] = []
        if can_fin:
            for st in self.stop_ids:
                if st < len(logits):
                    valid_ids.append(st)
                    valid_logits.append(float(logits[st]))

        # Sort pool descending so greedy picks the very first match without testing all of them.
        if pool:
            pool_arr = np.asarray(pool, dtype=np.int32)
            pool_scores = logits[pool_arr]
            best_stop_score = max(valid_logits) if valid_logits else -1e30
            order = pool_arr[np.argsort(-pool_scores)]
            for tid in order:
                t = int(tid)
                sc = float(logits[t])
                if temperature <= 0.0 and sc <= best_stop_score and valid_ids:
                    break
                piece = self.pieces[t]
                nsid = self.engine.step_str(sid, piece)
                if nsid >= 0:
                    if temperature <= 0.0:
                        self.sid = nsid
                        return t
                    valid_ids.append(t)
                    valid_logits.append(sc)
                    if len(valid_ids) >= 128:
                        break

        if not valid_ids:
            # Grammar deadlock fallback: return best stop_id or argmax to avoid crashing loop.
            for st in self.stop_ids:
                return st
            return int(np.argmax(logits))

        if temperature <= 0.0:
            best_i = int(np.argmax(valid_logits))
            chosen = valid_ids[best_i]
        else:
            arr = np.asarray(valid_logits, dtype=np.float32)
            z = (arr - np.max(arr)) / temperature
            p = np.exp(z)
            p /= p.sum()
            ord_i = np.argsort(-p)
            cdf = np.cumsum(p[ord_i])
            cut = int(np.searchsorted(cdf, top_p)) + 1
            sub = ord_i[:max(1, cut)]
            probs = p[sub]
            probs /= probs.sum()
            chosen = int(self._rng.choice(np.asarray(valid_ids)[sub], p=probs))

        if chosen not in self.stop_ids and chosen < self.vocab_size:
            piece = self.pieces[chosen]
            if piece is not None:
                nsid = self.engine.step_str(sid, piece)
                if nsid >= 0:
                    self.sid = nsid
        return chosen


def load_grammar(grammar_arg: Optional[str] = None,
                 json_schema_arg: Optional[str] = None) -> Optional[GBNFGrammar]:
    """Load GBNF grammar from file path, `'json'`, or a JSON schema file path."""
    if json_schema_arg:
        schema = json.loads(Path(json_schema_arg).read_text(encoding="utf-8"))
        return GBNFGrammar.from_string(json_schema_to_gbnf(schema))
    if not grammar_arg:
        return None
    if grammar_arg.lower() == "json":
        return GBNFGrammar.from_string(BUILTIN_JSON_GBNF)
    return GBNFGrammar.from_file(grammar_arg)
