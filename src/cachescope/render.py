"""Task-content-free, fixed-schema rendering of normalized cache reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .canonical import sha256_bytes
from .types import CacheUsageReport


TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class BinConfig:
    """Frozen development-time binning and slot parameters."""

    token_bin_width: int = 256
    reuse_bin_basis_points: int = 500
    integer_width: int = 8
    reuse_width: int = 4
    target_tokens: int | None = None
    pad_atom: str = " pad"

    def __post_init__(self) -> None:
        if self.token_bin_width < 1:
            raise ValueError("token_bin_width must be positive")
        if not 1 <= self.reuse_bin_basis_points <= 10_000:
            raise ValueError("reuse_bin_basis_points must be in [1, 10000]")
        if self.integer_width < 1 or self.reuse_width < 1:
            raise ValueError("field widths must be positive")
        if self.target_tokens is not None and self.target_tokens < 1:
            raise ValueError("target_tokens must be positive")
        if not self.pad_atom:
            raise ValueError("pad_atom must be non-empty")


@dataclass(frozen=True)
class RenderedObservation:
    text: str
    source_call_index: int
    token_count: int | None
    sha256: str
    available: bool


class CacheReportRenderer:
    """Render only binned execution measurements, never task content."""

    def __init__(
        self, config: BinConfig | None = None, token_counter: TokenCounter | None = None
    ):
        self.config = config or BinConfig()
        self.token_counter = token_counter
        if self.config.target_tokens is not None and token_counter is None:
            raise ValueError("target_tokens requires a provider-specific token_counter")

    def render(self, report: CacheUsageReport) -> RenderedObservation:
        c = self.config
        cached = self._token_bin(report.cached_input_tokens)
        total = self._token_bin(report.total_input_tokens)
        creation = self._token_bin(report.cache_creation_input_tokens)
        reuse = self._reuse_bin(report.normalized_reuse)
        body = (
            "<cachescope_v1 "
            f"source_call={report.source_call_index:06d} "
            f"cached_bin={cached} total_bin={total} "
            f"reuse_bin={reuse} creation_bin={creation} "
            f"valid_tcw={report.validity.tcw_bits}"
        )

        if c.target_tokens is None:
            text = body + ">"
            token_count = self.token_counter(text) if self.token_counter else None
        else:
            assert self.token_counter is not None
            text = body + ">"
            token_count = self.token_counter(text)
            while token_count < c.target_tokens:
                candidate = body + c.pad_atom + ">"
                candidate_count = self.token_counter(candidate)
                if candidate_count <= token_count:
                    raise ValueError("pad_atom does not increase token count")
                if candidate_count > c.target_tokens:
                    raise ValueError("pad_atom cannot reach target_tokens exactly")
                body += c.pad_atom
                text = candidate
                token_count = candidate_count
            if token_count != c.target_tokens:
                raise ValueError("rendered slot exceeds target_tokens")

        return RenderedObservation(
            text=text,
            source_call_index=report.source_call_index,
            token_count=token_count,
            sha256=sha256_bytes(text.encode("utf-8")),
            available=any(report.validity.as_dict().values()),
        )

    def _token_bin(self, value: int | None) -> str:
        width = self.config.integer_width
        if value is None:
            return "X" * width
        index = value // self.config.token_bin_width
        encoded = f"{index:0{width}d}"
        if len(encoded) != width:
            raise ValueError("token bin exceeds configured field width")
        return encoded

    def _reuse_bin(self, value: float | None) -> str:
        width = self.config.reuse_width
        if value is None:
            return "X" * width
        basis_points = min(10_000, max(0, int(value * 10_000)))
        index = min(
            basis_points // self.config.reuse_bin_basis_points,
            10_000 // self.config.reuse_bin_basis_points,
        )
        encoded = f"{index:0{width}d}"
        if len(encoded) != width:
            raise ValueError("reuse bin exceeds configured field width")
        return encoded
