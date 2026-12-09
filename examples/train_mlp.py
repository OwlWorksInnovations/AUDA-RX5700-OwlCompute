#!/usr/bin/env python3
"""Train a small MLP entirely with OwlCompute GPU tensor operations.

This script uses the Python bindings and never falls back to CPU execution for
the model.  A NumPy reference is available via --verify for correctness checks.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import owlcompute as owl


def make_blobs(seed: int, samples_per_class: int, classes: int, noise: float = 0.18):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for c in range(classes):
        angle = 2.0 * np.pi * c / classes + (np.pi / 4.0 if classes == 4 else 0.0)
        center = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
        x = center + rng.normal(0.0, noise, size=(samples_per_class, 2)).astype(np.float32)
        xs.append(x)
        ys.append(np.full((samples_per_class,), c, dtype=np.int32))
    return np.concatenate(xs), np.concatenate(ys)


def init_weights(inputs: int, hidden: int, classes: int, seed: int):
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-np.sqrt(6.0 / inputs), np.sqrt(6.0 / inputs),
                     size=(inputs, hidden)).astype(np.float32)
    w2 = rng.uniform(-np.sqrt(6.0 / hidden), np.sqrt(6.0 / hidden),
                     size=(hidden, classes)).astype(np.float32)
    return w1, np.zeros(hidden, np.float32), w2, np.zeros(classes, np.float32)


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float((logits.argmax(axis=1) == labels).mean())


def cpu_grads(x, y, w1, b1, w2, b2):
    z1 = x @ w1 + b1
    h = np.maximum(z1, 0)
    logits = h @ w2 + b2
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    b = x.shape[0]
    dlogits = p.copy()
    dlogits[np.arange(b), y] -= 1.0
    dlogits /= b
    dw2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ w2.T
    dz1 = dh * (z1 > 0)
    dw1 = x.T @ dz1
    db1 = dz1.sum(axis=0)
    loss = -np.log(np.maximum(p[np.arange(b), y], 1e-30)).mean()
    return float(loss), dw1, db1, dw2, db2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--classes", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--print-every", type=int, default=25)
    args = ap.parse_args()

    ctx = owl.Context()
    print(f"OwlCompute {owl.__version__} on {ctx.device_name} ({ctx.device_uuid})")

    x_np, y_np = make_blobs(args.seed ^ 0x9E3779B9, args.samples, args.classes)
    w1_np, b1_np, w2_np, b2_np = init_weights(2, args.hidden, args.classes, args.seed)

    X = ctx.tensor(x_np.shape, dtype=np.float32, data=x_np)
    Y = ctx.tensor(y_np.shape, dtype=np.int32, data=y_np)
    W1 = ctx.tensor(w1_np.shape, dtype=np.float32, data=w1_np, requires_grad=True)
    B1 = ctx.tensor(b1_np.shape, dtype=np.float32, data=b1_np, requires_grad=True)
    W2 = ctx.tensor(w2_np.shape, dtype=np.float32, data=w2_np, requires_grad=True)
    B2 = ctx.tensor(b2_np.shape, dtype=np.float32, data=b2_np, requires_grad=True)
    params = [W1, B1, W2, B2]
    m = [ctx.zeros(p.shape) for p in params]
    v = [ctx.zeros(p.shape) for p in params]

    started = time.perf_counter()
    gpu_ms = 0.0
    loss_val = float("nan")
    logits_np = None
    for step in range(1, args.steps + 1):
        for p in params:
            p.zero_grad()
        h = (X @ W1).bias_relu(B1)
        logits = (h @ W2).bias_add(B2)
        loss = owl.cross_entropy(logits, Y)
        loss.backward()
        for p, mi, vi in zip(params, m, v):
            g = p.grad
            if g is None:
                raise RuntimeError("missing gradient; autograd did not run on GPU")
            if args.optimizer == "adam":
                owl.adam_step(p, g, mi, vi, step, args.lr)
            else:
                owl.sgd_step(p, g, args.lr)
        ctx.flush()
        gpu_ms += ctx.last_gpu_ms

        report = (step == 1 or step == args.steps or step % args.print_every == 0)
        if report:
            # Results are pulled back to the host only when needed; per-step
            # downloads would otherwise dominate wall time.
            loss_val = float(loss.numpy().sum())
            logits_np = logits.numpy()

        if args.verify and step == 1:
            _, dw1, db1, dw2, db2 = cpu_grads(x_np, y_np, w1_np, b1_np, w2_np, b2_np)
            errs = [
                float(np.abs(W1.grad.numpy() - dw1).max()),
                float(np.abs(B1.grad.numpy() - db1).max()),
                float(np.abs(W2.grad.numpy() - dw2).max()),
                float(np.abs(B2.grad.numpy() - db2).max()),
            ]
            print("first-step gradient max errors vs NumPy:", errs)
            if max(errs) > 2e-4:
                raise SystemExit("gradient verification failed")

        if report:
            print(f"step {step:5d}  loss {loss_val:.6f}  acc {accuracy(logits_np, y_np):.3f}  "
                  f"gpu {ctx.last_gpu_ms:.3f} ms")

    elapsed = time.perf_counter() - started
    print(f"final loss {loss_val:.6f}  acc {accuracy(logits_np, y_np):.4f}")
    print(f"{elapsed / args.steps * 1000:.2f} ms/step wall, "
          f"{gpu_ms / args.steps:.3f} ms/step GPU, "
          f"{x_np.shape[0] * args.steps / elapsed:.0f} samples/s")


if __name__ == "__main__":
    main()
