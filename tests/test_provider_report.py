from __future__ import annotations

import unittest

from cachescope.normalize import ProviderUsageNormalizer
from cachescope.render import CacheReportRenderer


class ProviderReportTests(unittest.TestCase):
    def test_openai_zero_is_measured_not_missing(self) -> None:
        report = ProviderUsageNormalizer.normalize(
            "openai",
            {
                "input_tokens": 2_048,
                "input_tokens_details": {"cached_tokens": 0},
            },
            1,
        )
        self.assertEqual(report.total_input_tokens, 2_048)
        self.assertEqual(report.cached_input_tokens, 0)
        self.assertIsNone(report.cache_creation_input_tokens)
        self.assertEqual(report.validity.tcw_bits, "110")

    def test_anthropic_total_includes_all_input_classes(self) -> None:
        report = ProviderUsageNormalizer.normalize(
            "anthropic",
            {
                "input_tokens": 100,
                "cache_read_input_tokens": 600,
                "cache_creation_input_tokens": 50,
            },
            2,
        )
        self.assertEqual(report.total_input_tokens, 750)
        self.assertEqual(report.cached_input_tokens, 600)
        self.assertEqual(report.cache_creation_input_tokens, 50)
        self.assertEqual(report.validity.tcw_bits, "111")

    def test_renderer_contains_only_binned_measurements(self) -> None:
        report = ProviderUsageNormalizer.normalize(
            "openai",
            {
                "input_tokens": 4_096,
                "input_tokens_details": {"cached_tokens": 2_048},
            },
            3,
        )
        rendered = CacheReportRenderer().render(report)
        self.assertIn("source_call=000003", rendered.text)
        self.assertIn("valid_tcw=110", rendered.text)
        self.assertNotIn("4096", rendered.text)
        self.assertNotIn("2048", rendered.text)


if __name__ == "__main__":
    unittest.main()
