# SPDX-License-Identifier: Apache-2.0
"""Check PD validation orchestration without a model or accelerator."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestKimiPDValidation(unittest.TestCase):
    def run_validation(self, corrupt_reference=False):
        source = Path(__file__).resolve().parents[2] / "examples/disaggregated_prefill_v1/validate_kimi_dspark_pd.py"
        spec = importlib.util.spec_from_file_location("pd_validation", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference_calls = []

        def complete(base, prompt, name, output, max_tokens=64):
            if base == "prefill":
                self.assertEqual(max_tokens, 1, "producer must only execute prefill")
                reference_calls.append((len(prompt), name))
            tokens = list(range(1000 + len(prompt), 1000 + len(prompt) + max_tokens))
            if corrupt_reference and name == "target_only_2049_63":
                tokens[0] += 1
            return tokens

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "case.json").write_text(json.dumps({"mla_cache_mode": "C8", "block_size": 1664}))
            module.__file__ = str(root / "validate_requests.py")
            opener = unittest.mock.Mock()
            opener.open.side_effect = lambda *args, **kwargs: io.BytesIO(b"metrics")
            with (
                patch("sys.argv", ["validate", "--url", "pd", "--prefill", "prefill", "--output", folder]),
                patch.object(module, "post", return_value={"tokens": [1]}),
                patch.object(module, "complete", side_effect=complete),
                patch.object(module.urllib.request, "build_opener", return_value=opener),
            ):
                module.main()
            summary = json.loads((root / "validation.json").read_text())
            self.assertEqual(summary["status"], "passed")
        return reference_calls

    def test_full_reference_uses_only_prefill(self):
        calls = self.run_validation()
        self.assertEqual([length for length, _ in calls], list(range(32, 96)) + list(range(2049, 2113)))

    def test_last_reference_token_is_checked(self):
        with self.assertRaisesRegex(AssertionError, "PD output differs.*2049"):
            self.run_validation(corrupt_reference=True)


if __name__ == "__main__":
    unittest.main()
