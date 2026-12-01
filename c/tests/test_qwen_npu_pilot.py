import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

if importlib.util.find_spec("numpy"):
    import numpy as np
    spec = importlib.util.spec_from_file_location(
        "qwen_npu_pilot", Path(__file__).resolve().parents[1] / "tools" / "qwen_npu_pilot.py")
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
else:
    np = None


@unittest.skipUnless(np is not None, "optional NumPy is not installed")
class QwenNpuPilotTest(unittest.TestCase):
    def test_safetensors_weight_and_truncation(self):
        data = (np.arange(np.prod(pilot.SHAPE)) % 31).astype("<f2").reshape(pilot.SHAPE)
        header = {pilot.TENSOR: {"dtype": "F16", "shape": list(pilot.SHAPE),
                                 "data_offsets": [0, data.nbytes]}}
        encoded = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data.tobytes())
            actual = pilot.load_weight(path)
            np.testing.assert_array_equal(actual, data.astype(np.float32))
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size - 2)
            with self.assertRaisesRegex(ValueError, "truncated tensor"):
                pilot.load_weight(path)

    def test_bad_header_and_tensor_shape_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", pilot.MAX_HEADER + 1))
            with self.assertRaisesRegex(ValueError, "header size"):
                pilot.load_weight(path)
            header = {pilot.TENSOR: {"dtype": "F16", "shape": [1, 1], "data_offsets": [0, 2]}}
            encoded = json.dumps(header).encode()
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0\0")
            with self.assertRaisesRegex(ValueError, "dtype or shape"):
                pilot.load_weight(path)

    def test_error_metric_rejects_nonfinite_outputs(self):
        self.assertEqual(pilot.relative_l2([0, 0], [0, 0]), 0)
        self.assertAlmostEqual(pilot.relative_l2([-3, -4], [3, 4]), 2)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pilot.relative_l2([float("nan")], [0])
        with self.assertRaisesRegex(ValueError, "shapes"):
            pilot.relative_l2([1, 2], [1])
        with self.assertRaisesRegex(ValueError, "shapes"):
            pilot.relative_l2([], [])

    def test_nonfinite_inputs_are_rejected_before_cpu_execution(self):
        weight = np.array([[float("nan")]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pilot.cpu_reference(Path("not-an-executable"), weight, np.ones((1, 1)), 1, 1)

    @unittest.skipUnless(importlib.util.find_spec("openvino"), "optional OpenVINO is not installed")
    def test_runtime_inputs_and_device_are_checked(self):
        import openvino as ov

        class FakeRequest:
            def __init__(self, freeze_weight=False):
                self.freeze_weight = freeze_weight
                self.weight = None
                self.inputs = [np.zeros((1, 2), dtype=np.float32),
                               np.zeros((2, 2), dtype=np.float16)]
                self.output = None

            def get_input_tensor(self, index):
                return mock.Mock(data=self.inputs[index])

            def get_output_tensor(self, index):
                return mock.Mock(data=self.output)

            def infer(self):
                x, weight = self.inputs
                if self.weight is None:
                    self.weight = weight.copy()
                if self.freeze_weight:
                    weight = self.weight
                self.output = x @ weight.astype(np.float32).T

        core = mock.MagicMock()
        compiled = core.compile_model.return_value
        compiled.get_property.return_value = ["NPU"]
        compiled.create_infer_request.return_value = FakeRequest()
        x = np.array([[1, 2]], dtype=np.float32)
        weight = np.array([[2, 1], [1, -1]], dtype=np.float32)
        with mock.patch.object(ov, "Core", return_value=core):
            output, timing = pilot.npu_projection(x, weight, 2)
            np.testing.assert_array_equal(output, x @ weight.T)
            self.assertEqual(len(timing["samples_ms"]), 2)
            compiled.create_infer_request.return_value = FakeRequest(freeze_weight=True)
            with self.assertRaisesRegex(RuntimeError, "changed runtime inputs"):
                pilot.npu_projection(x, weight, 1)
            compiled.get_property.return_value = ["CPU"]
            with self.assertRaisesRegex(RuntimeError, "unexpected execution device"):
                pilot.npu_projection(x, weight, 1)

    @unittest.skipUnless(os.environ.get("COLI_QWEN_NPU_REFERENCE"),
                         "CPU reference executable not supplied")
    def test_reference_runs_the_engine_kernel(self):
        rng = np.random.default_rng(42)
        weight = rng.normal(size=(8, 64)).astype(np.float32)
        x = rng.normal(size=(3, 64)).astype(np.float32)
        qweight, y, timing = pilot.cpu_reference(
            Path(os.environ["COLI_QWEN_NPU_REFERENCE"]), weight, x, 3, 1)
        scale = np.max(np.abs(x), axis=1, keepdims=True) / 127
        xq = np.clip(np.rint(x / scale), -127, 127) * scale
        np.testing.assert_allclose(y, xq @ qweight.T, rtol=2e-5, atol=2e-5)
        self.assertEqual(len(timing["samples_ms"]), 3)


if __name__ == "__main__":
    unittest.main()
