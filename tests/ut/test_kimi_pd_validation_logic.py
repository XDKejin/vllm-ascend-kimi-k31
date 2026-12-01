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
    def run_validation(self, corrupt_reference=False, reset_reference=False, reset_success=True):
        source = Path(__file__).resolve().parents[2] / "examples/disaggregated_prefill_v1/validate_kimi_dspark_pd.py"
        spec = importlib.util.spec_from_file_location("pd_validation", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference_calls = []
        executed = []

        def complete(base, prompt, name, output, max_tokens=64):
            executed.append(name)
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
            argv = ["validate", "--url", "pd", "--prefill", "prefill", "--output", folder]
            if reset_reference:
                argv.append("--reset-reference-cache")
            with (
                patch("sys.argv", argv),
                patch.object(module, "post", return_value={"tokens": [1], "success": reset_success}) as post,
                patch.object(module, "complete", side_effect=complete),
                patch.object(module.urllib.request, "build_opener", return_value=opener),
            ):
                try:
                    module.main()
                finally:
                    if corrupt_reference:
                        summary = json.loads((root / "validation.json").read_text())
                        self.assertEqual(summary["status"], "failed")
                        self.assertIn("first token index=63", summary["failures"][0])
                        self.assertIn("repeat_100000", executed)
                        self.assertIn("reordered_4097", executed)
                if reset_reference:
                    self.assertEqual(sum(c.args[0] == "prefill/reset_prefix_cache" for c in post.call_args_list), 128)
            summary = json.loads((root / "validation.json").read_text())
            self.assertEqual(summary["status"], "passed")
        return reference_calls

    def test_full_reference_uses_only_prefill(self):
        calls = self.run_validation()
        self.assertEqual([length for length, _ in calls], list(range(32, 96)) + list(range(2049, 2113)))

    def test_last_reference_token_is_checked(self):
        with self.assertRaisesRegex(AssertionError, "PD output differs.*2049"):
            self.run_validation(corrupt_reference=True)

    def test_fresh_prefill_reference_clears_prefix_cache(self):
        self.run_validation(reset_reference=True)

    def test_failed_cache_reset_rejects_fresh_reference(self):
        with self.assertRaisesRegex(AssertionError, "P prefix cache reset failed"):
            self.run_validation(reset_reference=True, reset_success=False)


if __name__ == "__main__":
    unittest.main()
