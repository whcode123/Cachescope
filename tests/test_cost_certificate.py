from __future__ import annotations

import unittest

from cachescope.cost_certificate import (
    CostCertificateConfig,
    provider_cost_certificate,
)


class ProviderCostCertificateTests(unittest.TestCase):
    def test_positive_certificate_uses_frozen_price_spread(self) -> None:
        certificate = provider_cost_certificate(
            calibration_cached_read_tokens=1_000,
            current_cached_read_tokens=2_000,
        )
        self.assertEqual(
            certificate.cache_boundary_tokens_before_edit,
            1_256,
        )
        self.assertEqual(certificate.reusable_tokens_behind_edit, 744)
        self.assertEqual(certificate.gross_saving_units, 178_560)
        self.assertEqual(certificate.safety_margin_units, 76_800)
        self.assertEqual(certificate.net_saving_units, 101_760)
        self.assertTrue(certificate.eligible)

    def test_nonpositive_certificate_fails_closed(self) -> None:
        certificate = provider_cost_certificate(
            calibration_cached_read_tokens=1_000,
            current_cached_read_tokens=1_500,
        )
        self.assertEqual(certificate.reusable_tokens_behind_edit, 244)
        self.assertEqual(certificate.net_saving_units, -18_240)
        self.assertFalse(certificate.eligible)

    def test_cache_write_savings_are_not_an_input(self) -> None:
        self.assertNotIn(
            "cache_write",
            provider_cost_certificate(
                calibration_cached_read_tokens=0,
                current_cached_read_tokens=0,
            ).as_dict(),
        )

    def test_invalid_price_order_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CostCertificateConfig(
                uncached_input_price_units=60,
                cached_read_price_units=60,
            )


if __name__ == "__main__":
    unittest.main()
