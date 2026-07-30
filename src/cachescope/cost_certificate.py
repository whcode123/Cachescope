"""Provider-cost certificate for cache-sensitive status persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CostCertificateConfig:
    """Integer price units and conservative token margins.

    The price-unit scale is arbitrary.  The defaults are the frozen provider
    prices multiplied by 1,000: 0.30 for uncached input and 0.06 for cached
    reads.  Cache-write savings are deliberately ignored.
    """

    uncached_input_price_units: int = 300
    cached_read_price_units: int = 60
    boundary_padding_tokens: int = 256
    safety_margin_tokens: int = 256
    maximum_deferred_provider_requests: int = 3

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if self.uncached_input_price_units <= 0:
            raise ValueError("uncached input price must be positive")
        if not (
            0
            <= self.cached_read_price_units
            < self.uncached_input_price_units
        ):
            raise ValueError("cached-read price must be below uncached price")
        if self.boundary_padding_tokens < 0:
            raise ValueError("boundary padding must be non-negative")
        if self.safety_margin_tokens < 0:
            raise ValueError("safety margin must be non-negative")
        if self.maximum_deferred_provider_requests < 1:
            raise ValueError("deferral bound must be positive")


@dataclass(frozen=True)
class ProviderCostCertificate:
    calibration_cached_read_tokens: int
    current_cached_read_tokens: int
    cache_boundary_tokens_before_edit: int
    reusable_tokens_behind_edit: int
    gross_saving_units: int
    safety_margin_units: int
    net_saving_units: int
    eligible: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def provider_cost_certificate(
    *,
    calibration_cached_read_tokens: int,
    current_cached_read_tokens: int,
    config: CostCertificateConfig | None = None,
) -> ProviderCostCertificate:
    """Return a conservative lower bound on one-call avoided input cost.

    A materialized Todo edit can preserve tokens through the calibrated edit
    boundary but can invalidate cached tokens behind it.  The certificate
    values only that suffix at the uncached-versus-cached-read price spread,
    ignores any cache-write saving, and subtracts a fixed safety margin.
    """

    for name, value in (
        (
            "calibration_cached_read_tokens",
            calibration_cached_read_tokens,
        ),
        ("current_cached_read_tokens", current_cached_read_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    selected = config or CostCertificateConfig()
    boundary = (
        calibration_cached_read_tokens
        + selected.boundary_padding_tokens
    )
    reusable = max(current_cached_read_tokens - boundary, 0)
    gross = reusable * (
        selected.uncached_input_price_units
        - selected.cached_read_price_units
    )
    margin = (
        selected.safety_margin_tokens
        * selected.uncached_input_price_units
    )
    net = gross - margin
    return ProviderCostCertificate(
        calibration_cached_read_tokens=(
            calibration_cached_read_tokens
        ),
        current_cached_read_tokens=current_cached_read_tokens,
        cache_boundary_tokens_before_edit=boundary,
        reusable_tokens_behind_edit=reusable,
        gross_saving_units=gross,
        safety_margin_units=margin,
        net_saving_units=net,
        eligible=net > 0,
    )
