"""The fixture is an archived run. These tests never open a GPU or model."""
import json
import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmark import HERE, run_gpu, verify
from verify_dual import check


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / "record.json").read_text(encoding="utf-8"))

    def corrupt(self, prefix, old, new):
        row, = [e for e in self.data if e[2].startswith(prefix)]
        self.assertIn(old, row[2])
        row[2] = row[2].replace(old, new, 1)
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_refused_or_unrecognized_preflight_never_reads_model_or_launches_chat(self):
        args = SimpleNamespace(index=1, uuid="1" * 32, exe=Mock(), model=Mock())
        args.exe.resolve.return_value = "test-runner"
        args.model.resolve.return_value = "test-checkpoint"
        for status, output in [(1, "BURN_HOST_OK weights=1"), (0, ""), (0, "BURN_HOST_OK weights=0")]:
            with self.subTest(status=status, output=output), patch("benchmark.subprocess.run") as run, \
                    patch("benchmark.subprocess.Popen") as chat:
                run.return_value = SimpleNamespace(returncode=status, stdout=output, stderr="blocked")
                with self.assertRaisesRegex(ValueError, "protected host preflight failed"):
                    run_gpu(args)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0], ["test-runner", "test-checkpoint", "preflight"])
                args.model.open.assert_not_called()
                chat.assert_not_called()

    def test_old_cache_is_too_large_for_a_new_run(self):
        with self.assertRaisesRegex(ValueError, "cache cap exceeded"):
            verify(self.data, cap_mib=3072)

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

    def test_live_verification_requires_a_process_budget(self):
        with self.assertRaisesRegex(ValueError, "missing reported process budget"):
            verify(self.data, require_process_budget=True)

    def test_reported_budget_charges_existing_usage_once(self):
        # Synthetic accounting fields in a private copy of the archived events.
        budget = 7519494144
        for event in self.data:
            line = event[2]
            if line.startswith("Burn VRAM policy:"):
                event[2] = (f"Burn VRAM policy: index=1 process_budget={budget} opening_usage=1000000 "
                            "limit=6766544729 reserve=751949415 bytes")
            elif line.startswith("Burn VRAM finish:"):
                event[2] = (f"Burn VRAM finish: MiniCpmVulkan(1) process_budget={budget} "
                            "free=1369464832 used=6150029312 allocated=6149487656 "
                            "remaining=617057073 bytes reserve=751949415")
            elif line.startswith(("BURN_TURN ", "BURN_READY ", "BURN_FINAL ")):
                event[2] += f", process_budget: {budget}, reserve: 751949415"
        verify(self.data, require_process_budget=True)
        self.corrupt("Burn VRAM finish:", "remaining=617057073", "remaining=617515417")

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


class DualRecordTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((HERE / "dual-rx580.json").read_text(encoding="utf-8"))

    def test_archived_dual(self):
        result = check(self.record)
        self.assertEqual(result["identical_replies"], 4)
        self.assertEqual(result["reserve_checks"], 3780)
        self.assertAlmostEqual(result["dual_tps"], 22.30816, places=4)

    def test_reserve_on_second_gpu(self):
        row, = [e for e in self.record["events"] if e[1] == "err" and e[2].startswith("BURN_FINAL ")]
        row[2] = row[2].replace("main_below_reserve: 0", "main_below_reserve: 1")
        with self.assertRaisesRegex(ValueError, "reserve breach"):
            check(self.record)

    def test_missing_gpu_routes(self):
        events = self.record["events"]
        events.remove(next(e for e in events if e[1] == "err" and e[2].startswith("verified GPU routes=")))
        with self.assertRaisesRegex(ValueError, "routes"):
            check(self.record)


if __name__ == "__main__":
    unittest.main()
