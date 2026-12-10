"""Run Ultralytics YOLOv8 / YOLOv11 inference on RX 5700 via OwlCompute (PyTorch backend).

    python examples/run_yolo.py yolov8n.pt path/to/image.jpg
"""
import argparse
import time

import owlcompute as owl
from owlcompute.yolo import accelerate_torch_model, compile_torch_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="Ultralytics .pt weights (e.g. yolov8n.pt, yolo11n.pt)")
    ap.add_argument("image", help="Path to image")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--eager", action="store_true", help="Use legacy per-layer eager wrapper")
    ap.add_argument("--precision", default="fp16p", choices=["fp32", "fp16p"])
    a = ap.parse_args()

    from ultralytics import YOLO

    owl.set_matmul_precision(a.precision)
    ctx = owl.Context()
    y = YOLO(a.weights)
    if a.eager:
        n = accelerate_torch_model(y.model, ctx)
        print(f"[owl-yolo] eager-accelerated {n} modules on {ctx.device_name} ({a.precision})", flush=True)
    else:
        y.model.model = compile_torch_model(y.model.model, ctx, input_shape=(1, 3, a.imgsz, a.imgsz))
        print(f"[owl-yolo] compiled NHWC FP16 graph on {ctx.device_name}", flush=True)

    # Warmup + timed run
    _ = y(a.image, verbose=False)
    t0 = time.perf_counter()
    results = y(a.image, verbose=False)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[owl-yolo] inference: {dt:.1f} ms")
    for r in results:
        print(r.boxes)


if __name__ == "__main__":
    main()
