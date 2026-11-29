"""INT8 post-training quantization with ONNX Runtime, plus CPU inference and timing.

Pipeline per trained model:
  PyTorch checkpoint -> FP32 ONNX -> INT8 ONNX (static quantization, QDQ format,
  per-channel INT8 weights, UINT8 activations, MinMax calibration on validation patches).
Both ONNX models are then run on the CPU with ONNX Runtime.
"""
import os
import time

import numpy as np

from src.data import load, crop


def prep_batch(arrays, i, j):
    """Patches i..j-1 -> float32 (B, C, 512, 512): crop 509, /10,000, reflect-pad to 512."""
    x = np.stack([np.asarray(crop(a[i:j])) for a in arrays], axis=1).astype(np.float32) / 10_000
    return np.pad(x, ((0, 0), (0, 0), (1, 2), (1, 2)), mode="reflect")


def export_onnx(model, n_bands, path):
    """Export a PyTorch model to ONNX with a dynamic batch size."""
    import torch
    model = model.cpu().eval()
    dummy = torch.zeros(1, n_bands, 512, 512)
    kw = dict(input_names=["x"], output_names=["logits"],
              dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)   # classic exporter (torch >= 2.5)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)                 # older torch
    return path


class CalibrationReader:
    """Feeds validation patches to the ONNX Runtime calibrator, one at a time."""

    def __init__(self, root, bands, n=64, split="val"):
        arrays = [load(root, split, f"L1C_{b}", "int16") for b in bands]
        idx = np.linspace(0, len(arrays[0]) - 1, n).astype(int)   # spread over the split
        self.batches = iter([prep_batch(arrays, k, k + 1) for k in idx])

    def get_next(self):
        x = next(self.batches, None)
        return None if x is None else {"x": x}


def io_nodes(model_path):
    """Names of the first node (reads the input) and last node (writes the output).

    Unnamed nodes are given names first, so they can be excluded from quantization.
    """
    import onnx
    m = onnx.load(model_path)
    changed = False
    for k, node in enumerate(m.graph.node):
        if not node.name:
            node.name = f"node_{k}"
            changed = True
    if changed:
        onnx.save(m, model_path)
    inp, out = m.graph.input[0].name, m.graph.output[0].name
    first = next(n.name for n in m.graph.node if inp in n.input)
    last = next(n.name for n in reversed(m.graph.node) if out in n.output)
    return [first, last]


def quantize(fp32_path, int8_path, reader, method="minmax", keep_io_fp32=False):
    """Static INT8 quantization.

    method: "minmax", "percentile" (99.999th percentile of activations) or "entropy".
    keep_io_fp32: keep the first and last layers in FP32, so the input reflectance and the
    output logits are not rounded to 8 bits.
    """
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = fp32_path.replace(".onnx", "_pre.onnx")
    src = fp32_path
    for kw in ({}, {"skip_symbolic_shape": True}):   # recommended graph clean-up (folds batch norm)
        try:
            quant_pre_process(fp32_path, pre, **kw)
            src = pre
            break
        except Exception as e:
            print(f"  pre-processing attempt failed ({type(e).__name__}); "
                  f"{'trying without symbolic shapes' if not kw else 'using the raw model'}")
    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    extra = {"CalibPercentile": 99.999} if method == "percentile" else {}
    exclude = io_nodes(src) if keep_io_fp32 else []
    if exclude:
        print(f"  kept in FP32: {exclude}")
    quantize_static(src, int8_path, reader, quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method=methods[method], nodes_to_exclude=exclude,
                    extra_options=extra)
    return int8_path


def session(path, threads=None):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def predict_all(sess, arrays, n, batch=4):
    """Predict n test patches. Returns a list of uint8 (509, 509) class maps."""
    preds = []
    for i in range(0, n, batch):
        j = min(i + batch, n)
        logits = sess.run(None, {"x": prep_batch(arrays, i, j)})[0]
        preds.extend(logits.argmax(axis=1)[:, 1:510, 1:510].astype(np.uint8))
    return preds


def latency_ms(path, n_bands, threads, repeats=20, warmup=3):
    """Median time (ms) for one 512x512 patch."""
    sess = session(path, threads)
    x = np.random.rand(1, n_bands, 512, 512).astype(np.float32) * 0.3
    for _ in range(warmup):
        sess.run(None, {"x": x})
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(None, {"x": x})
        times.append(1000 * (time.perf_counter() - t0))
    return float(np.median(times))


def size_mb(path):
    """Model size on disk, including an external weights file if present."""
    total = os.path.getsize(path)
    data = path + ".data"
    if os.path.exists(data):
        total += os.path.getsize(data)
    return total / 1e6
