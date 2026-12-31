"""CPU-only checks for the benchmark report using synthetic samples."""
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_draft import guarded_command, sample, summarize


def make_row(mode, output=5):
    data = dict(model_id="a", prompt=2, prompt_ids=[1, 2], generated=1, output_ids=[output],
                decode_s=0.5, prefill_s=1, decode_misses=2, decode_inflight=1, vram_slots=40,
                mtp_kept=0, mtp_dropped=0, mtp_dropped_extra_loads=0, mtp_ready=True, draft_ready=True)
    data["pass"] = 1
    return sample("NC_BENCH " + json.dumps(data), mode, 1)


class CompareDraft(unittest.TestCase):
    def test_sample(self):
        row = make_row("plain")
        self.assertNotIn("prompt_ids", row)
        self.assertNotIn("output_ids", row)
        self.assertEqual(row["misses_per_token"], 3)
        self.assertEqual(row["decode_tps"], 2)

    @patch("compare_draft.sys.platform", "linux")
    def test_memory_guard(self):
        for gib, pressure in ((15, 0), (27, 2)):
            with patch.object(Path, "read_text", side_effect=[f"MemAvailable: {gib << 20} kB", f"some avg10={pressure}"]):
                with self.assertRaises(SystemExit):
                    guarded_command(["bench"])
        with patch.object(Path, "read_text", side_effect=["MemAvailable: 28311552 kB", "some avg10=0.00"]):
            command = guarded_command(["bench"])
            self.assertIn("MemoryMax=16G", command)
            self.assertIn("MemorySwapMax=0", command)

    def test_parity(self):
        with contextlib.redirect_stdout(io.StringIO()):
            plain = make_row("plain")
            warm = make_row("mtp64")
            warm["pass"] = 4
            self.assertTrue(summarize([plain, warm]))
            self.assertFalse(summarize([plain, make_row("mtp64", 6)]))
            warm["mtp_ready"] = False
            self.assertFalse(summarize([plain, warm]))
            warm["model_id"] = "b"
            with self.assertRaises(ValueError):
                summarize([plain, warm])


if __name__ == "__main__":
    unittest.main()
