"""python tests/test_chatterbox_gpu.py <folder with the ONNX files>
Compares the GPU port with the CPU: the language model with onnxruntime on random prompts
(prefill, then single steps), the decoder with the NumPy path of the same graph and noise."""
import sys, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import owlcompute as owl
from owlcompute.chatterbox import SpeechLM

folder = Path(sys.argv[1])
ctx = owl.Context()
t = time.time(); lm = SpeechLM(ctx, folder / "language_model_quantized.onnx"); print("load %.1fs, %d layers" % (time.time() - t, lm.n_layers))
o = ort.SessionOptions(); o.intra_op_num_threads = 6; o.log_severity_level = 3
ref = ort.InferenceSession(str(folder / "language_model_quantized.onnx"), o, providers=["CPUExecutionProvider"])
emb = ort.InferenceSession(str(folder / "embed_tokens.onnx"), o, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0); B, T = 3, 50
embed = lambda i: emb.run(None, {"input_ids": i})[0]
x = embed(rng.integers(0, 6000, (B, T)))
cache = {i.name: np.zeros((B, 16, 0, 64), "f") for i in ref.get_inputs() if "past" in i.name}
lm.reserve(4, 512); n = 0; slots = [2, 0, 3]; ok = True
for step in range(6):
    b, s = x.shape[:2]
    pos = np.tile(np.arange(n, n + s), (b, 1)).astype("int64")
    want, *kv = ref.run(None, dict(inputs_embeds=x, position_ids=pos, attention_mask=np.ones((b, n + s), "int64"), **cache))
    cache = dict(zip(cache, kv)); want = want[:, -1]
    got = lm.forward(x, slots, n); n += s
    print("step %d  max diff %.4f  spread %.2f  same top: %s" % (step, abs(got - want).max(), want.std(), (got.argmax(1) == want.argmax(1)).all()))
    ok &= abs(got - want).max() < 0.5
    x = embed(want.argmax(1)[:, None].astype("int64"))
for B in (1, 24):
    lm.reserve(24, 768)
    xx = np.zeros((B, 1, 1024), "f"); lm.forward(xx, range(B), 500); t = time.time()
    for i in range(20): lm.forward(xx, range(B), 501 + i)
    print("batch %d: %.1f ms per step, %.0f tokens/s" % (B, (time.time() - t) * 50, 20 * B / (time.time() - t)))
print("memory %.2f GB" % (ctx.memory()[0] / 2**30))

from owlcompute.onnx_run import Runner
feeds = dict(speech_tokens=rng.integers(0, 6000, (1, 160)), speaker_embeddings=rng.standard_normal((1, 192), np.float32),
             speaker_features=rng.standard_normal((1, 200, 80), np.float32))
path = folder / "conditional_decoder.onnx"
want = Runner(None, path).run(**feeds)[0]
for precision, floor in (("fp32", 50), ("fp16p", 10)):
    r = Runner(ctx, path, precision=precision); r.run(**feeds); t = time.time(); got = r.run(**feeds)[0]; t = time.time() - t
    snr = 10 * np.log10((want ** 2).sum() / ((got - want) ** 2).sum()); ok &= bool(snr > floor)
    print("decoder %s: %.1f dB, %.1fs of sound in %.2fs, on the CPU: %s" % (precision, snr, got.size / 24000, t, dict(r.fallbacks)))
print("PASS" if ok else "FAIL"); sys.exit(not ok)
