"""Regression tests for the offline publication tools. No model or GPU required."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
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

    def test_reported_windows_comparisons(self):
        readme = check.read("README.md")
        report = json.loads(check.read("windows/experiments/holdout-20261231.json"))
        self.assertTrue(report["frozen"])
        for group in ("speed", "holdout"):
            runs = [r for r in report["runs"] if r["set"] == group]
            baseline = [r["decode"] for r in runs if r["engine"] == "llama.cpp"]
            engine = [r["decode"] for r in runs if r["engine"] == "ours"]
            self.assertEqual((len(baseline), len(engine)), (3, 3))
            b, a = median(baseline), median(engine)
            self.assertIn(f"{b:.2f} → {a:.2f} tok/s ({a / b:.2f}×)", readme)
            self.assertIn(f"{min(engine):.2f} to {max(engine):.2f} tok/s", readme)

    def test_published_charts_preserve_records(self):
        for machine in ("mac", "windows"):
            with self.subTest(machine=machine):
                html = prepare_pages.render(machine)
                data = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
                self.assertEqual(json.loads(data[1]), rows(machine))
                self.assertIn(f"<title>Dory 2.0 · {prepare_pages.TITLES[machine]}</title>", html)
                self.assertIn("Latest accepted score", html)
                self.assertIn("Measured memory", html)
                self.assertIn("top_.metrics.decode / base.metrics.decode", html)
                self.assertNotIn("Best so far", html)
                self.assertIn("kl.toExponential", html)
                self.assertIn('href="mac.html"', html)
                self.assertIn('href="windows.html"', html)
                self.assertIn('href="assembly.html"', html)

    def test_assembly_page_preserves_snapshot(self):
        page = prepare_pages.render("assembly")
        for name in ("mac", "windows", "assembly"):
            self.assertIn(f'href="{name}.html"', page)
        self.assertEqual(page.replace(prepare_pages.NAV, ""),
                         check.read("docs/figures/hill-climb-assembly.html"))
        self.assertEqual(prepare_pages.render("assembly", navigation=False),
                         check.read("docs/figures/hill-climb-assembly.html"))


if __name__ == "__main__":
    unittest.main()
