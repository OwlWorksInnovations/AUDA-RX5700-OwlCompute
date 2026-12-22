"""python tests/test_prefix_reuse.py <model.gguf> [more.gguf]
Prompt prefix reuse in GGUFModel.generate() must give the same greedy tokens as a cold cache."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import owlcompute as owl
from owlcompute.gguf import GGUFModel

ok = True
for path in sys.argv[1:]:
    ctx = owl.Context()
    m = GGUFModel(ctx, path, max_seq=1400)
    words = [int(i) for i in np.random.default_rng(5).integers(1000, 40000, 40)]
    system = words * 15  # 600 tokens
    turns = [words[3:20], words[8:30], words[1:12]]

    def cold(ids, n=24, **kw):
        m.reset_cache()
        t = time.perf_counter()
        out = m.generate(ids, max_new_tokens=n, stop_ids=[], **kw)[0]
        return out, time.perf_counter() - t

    def check(name, ids, **kw):
        global ok
        t = time.perf_counter()
        warm = m.generate(ids, max_new_tokens=24, stop_ids=[], **kw)[0]
        t = time.perf_counter() - t
        ref, tc = cold(ids)
        ok &= warm == ref
        print("  %-28s same tokens: %s  %.0f ms, cold %.0f ms" % (name, warm == ref, t * 1e3, tc * 1e3))
        return warm

    cold(system)
    hist = list(system)
    for i, turn in enumerate(turns):
        cold(hist)  # the previous request
        hist = hist + turn
        reply = check("turn %d" % (i + 1), hist)
        hist = hist + reply
    cold(system + turns[0])
    check("same system, other user", system + turns[1])
    cold(system)
    check("identical prompt", system)
    cold(system + turns[0])
    check("shorter prompt", system[:300])
    check("unrelated prompt", words[::-1] * 3)
    seen = []
    cold(system)
    check("streaming callback", system + turns[2], on_token=seen.append)
    # A prefill that dies half-way must not leave a stale prefix behind.
    cold(system + turns[0])
    real, m.forward = m.forward, lambda ids: (real(ids), (_ for _ in ()).throw(RuntimeError("x")))
    try:
        m.generate(system[:200] + words[::-1] * 5, max_new_tokens=4, stop_ids=[])
    except RuntimeError:
        pass
    m.forward = real
    check("after a failed request", system + turns[0])
print("PASS" if ok else "FAIL")
sys.exit(not ok)
