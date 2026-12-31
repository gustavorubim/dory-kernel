"""Regression tests for the offline publication tools. No model or GPU required."""
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_benchmark as check
import prepare_pages
import verify_reference


def rows(platform):
    return [json.loads(line) for line in check.read(f"{platform}/experiments/ledger.jsonl").splitlines()]


class ReferenceTests(unittest.TestCase):
    def test_isolated_generation(self):
        class Reference:
            ROOT = check.ROOT

            def golden(self):
                self.output = self.ROOT / "bench/golden"
                if self.ROOT == check.ROOT:
                    raise AssertionError("reference was not redirected")
                self.output.mkdir()
                (self.output / "logits.f32").write_bytes(b"fixture")

        ref = Reference()
        digest = verify_reference.generate_digest(ref)
        self.assertEqual(digest, hashlib.sha256(b"fixture").hexdigest())
        self.assertEqual(ref.ROOT, check.ROOT)
        self.assertFalse(ref.output.exists())


class RecordTests(unittest.TestCase):
    def test_corrected_windows_baseline(self):
        records = rows("windows")[:3]
        check.verify_ledger(records, "windows")
        with self.assertRaisesRegex(ValueError, "score differs"):
            check.verify_ledger([records[0], records[2]], "windows")

    def test_rejected_attempts_still_need_valid_scores(self):
        records = rows("mac")
        rejected = next(r for r in records if r["verdict"] == "reject")
        rejected["score"] += 0.05
        with self.assertRaisesRegex(ValueError, "score differs"):
            check.verify_ledger(records, "mac")

    def test_attempt_sequence(self):
        records = rows("mac")
        records[1]["attempt"] = 2
        with self.assertRaisesRegex(ValueError, "attempt sequence"):
            check.verify_ledger(records, "mac")

    def test_invalid_attempt_without_metrics(self):
        records = rows("windows")
        self.assertTrue(any(r["verdict"] == "invalid" and "metrics" not in r for r in records))
        check.verify_ledger(records, "windows")

    def test_nonfinite_metrics(self):
        records = rows("mac")
        records[1]["metrics"]["decode"] = float("nan")
        with self.assertRaises(ValueError):
            check.verify_ledger(records, "mac")

    def test_published_charts_preserve_records(self):
        for machine in ("mac", "windows"):
            with self.subTest(machine=machine):
                html = prepare_pages.render(machine)
                data = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
                self.assertEqual(json.loads(data[1]), rows(machine))
                self.assertIn("Latest accepted score", html)
                self.assertIn("kl.toExponential", html)
                self.assertIn('href="mac.html"', html)
                self.assertIn('href="windows.html"', html)


if __name__ == "__main__":
    unittest.main()
