"""The fixture is an archived run. These tests never open a GPU or model."""
import json
import unittest

from benchmark import HERE, verify


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / "record.json").read_text(encoding="utf-8"))

    def corrupt(self, prefix, old, new):
        row, = [e for e in self.data if e[2].startswith(prefix)]
        self.assertIn(old, row[2])
        row[2] = row[2].replace(old, new, 1)
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_saved_run(self):
        result = verify(self.data)
        self.assertAlmostEqual(result["tokens_per_s"], 85 / 3.343408)
        self.assertEqual(result["samples"], 927)
        self.assertEqual(result["min_margin_bytes"], 617515417)

    def test_combined_vulkan_rx580(self):
        events = json.loads((HERE / "vulkan-rx580.json").read_text(encoding="utf-8"))
        result = verify(events)
        self.assertAlmostEqual(result["tokens_per_s"], 85 / 3.3674723)
        self.assertEqual(result["matched_replies"], 4)
        self.assertEqual(result["samples"], 927)
        self.assertEqual(result["min_margin_bytes"], 617515417)

    def test_changed_answer(self):
        self.corrupt("Paris", "Paris", "PARIS")

    def test_breach(self):
        self.corrupt("BURN_FINAL", "below_reserve: 0", "below_reserve: 1")

    def test_negative_margin(self):
        self.corrupt("BURN_FINAL", "min_margin: ", "min_margin: -")

    def test_wrong_live_reserve(self):
        self.corrupt("Burn VRAM finish:", "reserve=751949415", "reserve=751949414")

    def test_missing_route(self):
        self.corrupt("verified GPU", "114048", "114047")

    def test_missing_turn(self):
        self.data.remove(next(e for e in self.data if e[2].startswith("BURN_TURN")))
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_invalid_timing(self):
        self.corrupt("BURN_TURN prefill_tokens: 27,", "0.040377900", "0.000000000")


if __name__ == "__main__":
    unittest.main()
