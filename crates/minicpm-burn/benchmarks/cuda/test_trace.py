"""Offline trace checks. These tests do not load a checkpoint or a GPU."""
import json
from pathlib import Path
import unittest

import benchmark

HERE = Path(__file__).resolve().parent


class TestTrace(unittest.TestCase):
    def setUp(self):
        self.trace = json.loads((HERE / "rtx5080.json").read_text("utf8"))

    def test_reference(self):
        stats = benchmark.verify(self.trace)
        self.assertEqual(stats["exact_replies"], [True] * 4)
        self.assertEqual(stats["decode_steps"], 85)
        self.assertGreaterEqual(stats["minimum_margin"], 128 << 20)

    def test_optimized_runs_and_matching_offload(self):
        hashes = set()
        baseline = benchmark.verify(self.trace)
        for suffix in ("optimized-1", "optimized-2", "optimized-3", "matched-offload"):
            trace = json.loads((HERE / f"rtx5080-{suffix}.json").read_text("utf8"))
            hashes.add(trace["executable_sha256"])
            stats = benchmark.verify(trace)
            self.assertEqual(stats["exact_replies"], [True] * 4)
            self.assertEqual((stats["prefill_tokens"], stats["decode_steps"]), (179, 85))
            self.assertGreaterEqual(stats["minimum_margin"], 128 << 20)
            self.assertLess(stats["ready_s"], 5)
            self.assertGreater(stats["tokens_per_s"], 25)
            self.assertLess(stats["prefill_s"], baseline["prefill_s"])
            if suffix == "matched-offload":
                self.assertEqual(stats["mapped"], baseline["mapped"])
        self.assertEqual(len(hashes), 1)

    def test_below_reserve_in_a_later_turn(self):
        last = next(e for e in reversed(self.trace["events"]) if e[2].startswith("BURN_TURN "))
        last[2] = last[2].replace("minimum_free=", "minimum_free=1 ignored=")
        with self.assertRaisesRegex(ValueError, "memory"):
            benchmark.verify(self.trace)

    def test_stale_memory_telemetry(self):
        last = next(e for e in reversed(self.trace["events"]) if e[2].startswith("BURN_TURN "))
        last[2] = last[2].replace("samples=", "samples=1 ignored=")
        with self.assertRaisesRegex(ValueError, "observations"):
            benchmark.verify(self.trace)

    def test_changed_token_boundary(self):
        first = next(e for e in self.trace["events"] if e[2].startswith("BURN_TURN "))
        first[2] = first[2].replace("prefill_tokens=27 ", "prefill_tokens=28 ")
        with self.assertRaisesRegex(ValueError, "boundaries"):
            benchmark.verify(self.trace)

    def test_bad_prompt_time(self):
        for event in self.trace["events"]:
            if event[2].startswith("BURN_TURN "):
                event[2] = event[2].replace("prefill_seconds=", "prefill_seconds=inf ignored=")
                break
        with self.assertRaisesRegex(ValueError, "prompt time"):
            benchmark.verify(self.trace)

    def test_first_attempt_is_not_output_parity(self):
        first = json.loads((HERE / "initial.json").read_text("utf8"))
        self.assertEqual(benchmark.verify(first)["exact_replies"], [True, True, False, False])

    def test_reserve_and_pin(self):
        self.trace["uuid"] = "different-device"
        with self.assertRaisesRegex(ValueError, "GPU"):
            benchmark.verify(self.trace)
        self.trace["uuid"] = "pinned-device"
        for event in self.trace["events"]:
            if event[2].startswith("BURN_TURN "):
                event[2] = event[2].replace("minimum_free=", "minimum_free=1 ignored=")
                break
        with self.assertRaisesRegex(ValueError, "memory"):
            benchmark.verify(self.trace)

    def test_missing_reading(self):
        self.trace["events"] = [e for e in self.trace["events"] if not e[2].startswith("BURN_READY ")]
        with self.assertRaisesRegex(ValueError, "BURN_READY"):
            benchmark.verify(self.trace)


if __name__ == "__main__":
    unittest.main()
