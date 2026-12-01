"""Compare one real Qwen projection on the existing CPU kernel and Intel NPU.

This is an isolated operation experiment, not an inference backend or a model
quality benchmark. Activations are synthetic; the checkpoint is read-only.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np

TENSOR = "model.layers.0.mlp.shared_expert.gate_proj.weight"
SHAPE = (512, 2048)
MAX_HEADER = 16 * 1024 * 1024


def load_weight(shard):
    with Path(shard).open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise ValueError("truncated safetensors header")
        header_size = struct.unpack("<Q", raw_size)[0]
        if not 0 < header_size <= MAX_HEADER:
            raise ValueError("invalid safetensors header size")
        raw_header = stream.read(header_size)
        if len(raw_header) != header_size:
            raise ValueError("truncated safetensors header")
        header = json.loads(raw_header)
        entry = header[TENSOR]
        if entry["dtype"] != "F16" or entry["shape"] != list(SHAPE):
            raise ValueError("unsupported tensor dtype or shape")
        start, end = entry["data_offsets"]
        if type(start) is not int or type(end) is not int or start < 0:
            raise ValueError("invalid tensor offsets")
        if end - start != np.prod(SHAPE) * 2:
            raise ValueError("invalid tensor byte length")
        stream.seek(8 + header_size + start)
        data = stream.read(end - start)
        if len(data) != end - start:
            raise ValueError("truncated tensor")
    weights = np.frombuffer(data, dtype="<f2").reshape(SHAPE).astype(np.float32)
    if not np.isfinite(weights).all():
        raise ValueError("non-finite checkpoint weights")
    return weights


def relative_l2(actual, reference):
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape or not actual.size:
        raise ValueError("output shapes differ or are empty")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("non-finite output")
    return float(np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-12))


def cpu_reference(executable, weights, x, repetitions, threads):
    if sys.byteorder != "little":
        raise RuntimeError("CPU reference protocol requires a little-endian host")
    if not np.isfinite(weights).all() or not np.isfinite(x).all():
        raise ValueError("non-finite CPU reference input")
    rows, width = x.shape
    out, weight_width = weights.shape
    if width != weight_width:
        raise ValueError("incompatible dimensions")
    payload = (struct.pack("<4I", rows, width, out, repetitions)
               + np.asarray(weights, dtype="<f4", order="C").tobytes()
               + np.asarray(x, dtype="<f4", order="C").tobytes())
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": str(threads), "COLI_DENSE_BITS": "8",
                "COLI_DENSE_IDOT": "1", "COLI_DENSE_INT4": ""})
    result = subprocess.run([str(executable)], input=payload, capture_output=True,
                            timeout=120, env=env)
    if result.returncode:
        raise RuntimeError(f"CPU reference failed: {result.stderr.decode(errors='replace')}")
    expected = out * width + out * 4 + rows * out * 4
    if len(result.stdout) != expected:
        raise RuntimeError("CPU reference returned an invalid output size")
    q = np.frombuffer(result.stdout, dtype=np.int8, count=out * width).reshape(out, width)
    scales = np.frombuffer(result.stdout, dtype="<f4", count=out, offset=out * width)
    y = np.frombuffer(result.stdout, dtype="<f4", count=rows * out,
                      offset=out * width + out * 4).reshape(rows, out)
    return q.astype(np.float32) * scales[:, None], y, json.loads(result.stderr)


def npu_projection(x, weight, repetitions):
    import openvino as ov
    from openvino import opset13 as ops

    core = ov.Core()
    a = ops.parameter(x.shape, np.float32, name="activation")
    w = ops.parameter(weight.shape, np.float16, name="weight")
    graph = ov.Model([ops.convert(ops.matmul(ops.convert(a, np.float16), w, False, True),
                                  np.float32)], [a, w])
    start = time.perf_counter()
    compiled = core.compile_model(graph, "NPU", {"PERFORMANCE_HINT": "LATENCY"})
    compile_ms = (time.perf_counter() - start) * 1000
    execution = compiled.get_property("EXECUTION_DEVICES")
    execution = [execution] if isinstance(execution, str) else list(execution)
    if not execution or any(str(device).split(".")[0] != "NPU" for device in execution):
        raise RuntimeError(f"unexpected execution device: {execution}")
    request = compiled.create_infer_request()
    start = time.perf_counter()
    weight_f16 = weight.astype(np.float16)
    activation_buffer = request.get_input_tensor(0).data
    weight_buffer = request.get_input_tensor(1).data
    weight_buffer[...] = weight_f16
    preparation_ms = (time.perf_counter() - start) * 1000
    samples = []
    answer = None
    for iteration in range(repetitions + 1):
        start = time.perf_counter()
        activation_buffer[...] = x
        request.infer()
        answer = request.get_output_tensor(0).data.copy()
        elapsed = (time.perf_counter() - start) * 1000
        if iteration == 0:
            first_ms = elapsed
        else:
            samples.append(elapsed)
    activation_buffer[...] = -x
    request.infer()
    inverse_x = request.get_output_tensor(0).data.copy()
    activation_buffer[...] = x
    weight_buffer[...] = -weight_f16
    request.infer()
    inverse_w = request.get_output_tensor(0).data.copy()
    input_check = relative_l2(inverse_x, -answer)
    weight_check = relative_l2(inverse_w, -answer)
    if input_check > 0.01 or weight_check > 0.01:
        raise RuntimeError("NPU did not correctly use changed runtime inputs")
    return answer, {"openvino": ov.__version__, "execution_devices": execution,
                    "compile_ms": compile_ms, "weight_preparation_ms": preparation_ms,
                    "first_ms": first_ms, "samples_ms": samples,
                    "negated_input_relative_l2": input_check,
                    "negated_weight_relative_l2": weight_check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Qwen model directory")
    parser.add_argument("--reference", type=Path, required=True, help="built CPU reference executable")
    parser.add_argument("--rows", type=int, choices=(1, 16, 32, 64, 128, 256), default=16)
    parser.add_argument("--repetitions", type=int, choices=range(1, 101), default=15)
    parser.add_argument("--threads", type=int, choices=range(1, 257), default=16)
    args = parser.parse_args()

    weights = load_weight(args.model / "model-00000.safetensors")
    x = np.random.default_rng(42).normal(0, 0.1, (args.rows, SHAPE[1])).astype(np.float32)
    quantized_weights, cpu, cpu_timing = cpu_reference(
        args.reference.resolve(), weights, x, args.repetitions, args.threads)
    npu, npu_timing = npu_projection(x, quantized_weights, args.repetitions)
    report = {
        "scope": "One real Qwen weight tensor, synthetic activations; not end-to-end inference",
        "tensor": TENSOR, "weight_shape": list(SHAPE), "rows": args.rows,
        "cpu": {"precision": "Colibri dense int8 weights and int8 activations",
                "threads": args.threads, **cpu_timing},
        "npu": {"precision": "dequantized int8 weights and activations converted to FP16",
                **npu_timing},
        "relative_l2_vs_cpu": relative_l2(npu, cpu),
        "max_absolute_difference": float(np.max(np.abs(npu - cpu))),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
