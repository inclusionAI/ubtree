import copy
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.ubtree.protocol import (
    COUNTS,
    PROTOCOL,
    REGIMES,
    load_workload,
    sha256,
    summarize,
)


def results():
    return [
        dict(
            protocol=PROTOCOL,
            manifest_sha256="pinned",
            regime=regime,
            temperature=temp,
            dataset=name,
            question=q,
            turn=t,
            method=method,
            decode_seconds=(2 if q % 2 else 4) if method == "ar" else 1.0,
            decode_tokens=4,
            acceptance_lengths=[2, 2],
        )
        for regime in REGIMES
        for temp in (0, 1)
        for name, count in COUNTS.items()
        for q in range(count)
        for t in range(2 if name == "mt-bench" else 1)
        for method in ("ar", "ubtree")
    ]


class UBTreeProtocolTest(unittest.TestCase):
    def test_complete_table_and_macro_average(self):
        rows = results()
        table = summarize(rows)
        self.assertEqual(len(table), 48)  # 42 cells and six arithmetic means
        for cell in table:
            self.assertAlmostEqual(cell["speedup"], 3.0)
            self.assertEqual(cell["acceptance"], 2.0)
        # Unequal token counts distinguish macro from pooled-token throughput.
        rows[0]["decode_tokens"] = 40
        table = summarize(rows)
        self.assertAlmostEqual(table[0]["speedup"], (127 * 3 + 3 - 3.6) / 128)

    def test_rejects_partial_duplicate_mixed_and_invalid_rows(self):
        original = results()
        cases = [original[:-1], original + [original[0]]]
        for key, value in [
            ("manifest_sha256", "other"),
            ("protocol", "legacy"),
            ("decode_tokens", 0),
            ("decode_seconds", float("nan")),
        ]:
            bad = copy.deepcopy(original)
            bad[0][key] = value
            cases.append(bad)
        bad = copy.deepcopy(original)
        bad[1]["acceptance_lengths"] = [17]
        cases.append(bad)
        for case in cases:
            with self.assertRaises(ValueError):
                summarize(case)

    def test_mt_bench_keeps_two_turns_and_pins_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mt.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps({"turns": ["first", "follow-up"]}) for _ in range(80)
                )
            )
            digest = sha256(path)
            self.assertEqual(len(load_workload(path, "mt-bench", digest)), 80)
            path.write_text(path.read_text() + "\n")
            with self.assertRaises(ValueError):
                load_workload(path, "mt-bench", digest)
            path.write_text(
                "\n".join(json.dumps({"turns": ["first"]}) for _ in range(80))
            )
            with self.assertRaises(ValueError):
                load_workload(path, "mt-bench", sha256(path))


if __name__ == "__main__":
    unittest.main()
