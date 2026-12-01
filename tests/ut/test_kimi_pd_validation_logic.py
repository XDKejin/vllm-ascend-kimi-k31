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
    def run_validation(self, corrupt_reference=False, fresh_reference=False):
        source = Path(__file__).resolve().parents[2] / "examples/disaggregated_prefill_v1/validate_kimi_dspark_pd.py"
        spec = importlib.util.spec_from_file_location("pd_validation", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference_calls = []
        executed = []
        salts = []

        def complete(base, prompt, name, output, max_tokens=64, cache_salt=None):
            executed.append(name)
            if base == "prefill":
                self.assertEqual(max_tokens, 1, "producer must only execute prefill")
                reference_calls.append((len(prompt), name))
                if fresh_reference:
                    self.assertTrue(cache_salt)
                    salts.append(cache_salt)
            else:
                self.assertIsNone(cache_salt)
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
            if fresh_reference:
                argv.append("--fresh-reference")
            with (
                patch("sys.argv", argv),
                patch.object(module, "post", return_value={"tokens": [1]}) as post,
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
                if fresh_reference:
                    self.assertEqual(len(set(salts)), 128)
                    self.assertFalse(any("reset_prefix_cache" in c.args[0] for c in post.call_args_list))
            summary = json.loads((root / "validation.json").read_text())
            self.assertEqual(summary["status"], "passed")
        return reference_calls

    def test_full_reference_uses_only_prefill(self):
        calls = self.run_validation()
        self.assertEqual([length for length, _ in calls], list(range(32, 96)) + list(range(2049, 2113)))

    def test_last_reference_token_is_checked(self):
        with self.assertRaisesRegex(AssertionError, "PD output differs.*2049"):
            self.run_validation(corrupt_reference=True)

    def test_fresh_prefill_reference_uses_independent_salts(self):
        self.run_validation(fresh_reference=True)


if __name__ == "__main__":
    unittest.main()
