import contextlib
import importlib.machinery
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
loader = importlib.machinery.SourceFileLoader("coli_npu_info_test", str(C / "coli"))
spec = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec)
loader.exec_module(cli)


class NpuInfoTest(unittest.TestCase):
    def run_info(self, inventory, json_mode):
        output = io.StringIO()
        with mock.patch("setup_hw.detect_compute_accelerators", return_value=inventory), \
             mock.patch.object(sys, "argv", ["coli", "npu", "info"] + (["--json"] if json_mode else [])), \
             contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                cli.main()
        self.assertEqual(result.exception.code, 0)
        return output.getvalue()

    def test_json_inventory_does_not_claim_readiness(self):
        inventory = {"inventory": "detected", "devices": [{"name": "NPU", "driver_status": "OK"}],
                     "backend_status": "not_probed", "memory_limit_bytes": None, "batch_buckets": None}
        report = json.loads(self.run_info(inventory, True))
        self.assertEqual(report["compute_accelerators"], inventory)
        self.assertEqual(report["native_registry"], "not_connected")
        self.assertEqual(report["universal_npu_offload"], "not_implemented")

    def test_unavailable_inventory_is_visible(self):
        inventory = {"inventory": "unavailable", "devices": [], "backend_status": "not_probed",
                     "memory_limit_bytes": None, "batch_buckets": None}
        text = self.run_info(inventory, False)
        self.assertIn("inventory: unavailable", text)
        self.assertIn("not probed", text)
        self.assertIn("not connected", text)


if __name__ == "__main__":
    unittest.main()
