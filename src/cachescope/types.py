"""Typed objects shared by the CacheScope intervention and its auditors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Arm(str, Enum):
    """Supported report-source conditions."""

    NONE = "none"
    PEER = "peer"
    SELF = "self"
    RULE = "rule"


@dataclass(frozen=True)
class FieldValidity:
    """Distinguish an unsupported field from a provider-reported zero."""

    total_input: bool
    cached_input: bool
    cache_creation: bool

    @property
    def tcw_bits(self) -> str:
        return "".join(
            "1" if value else "0"
            for value in (self.total_input, self.cached_input, self.cache_creation)
        )

    def as_dict(self) -> dict[str, bool]:
        return {
            "total_input": self.total_input,
            "cached_input": self.cached_input,
            "cache_creation": self.cache_creation,
        }


@dataclass(frozen=True)
class CacheUsageReport:
    """Normalized post-call report ``g_t=(p_t,q_t,w_t,v_t)``.

    ``None`` means that the provider did not report a field. A measured zero
    remains the integer ``0`` and carries a true validity bit.
    """

    provider: str
    source_call_index: int
    total_input_tokens: int | None
    cached_input_tokens: int | None
    cache_creation_input_tokens: int | None
    validity: FieldValidity
    raw_usage_sha256: str

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider must be non-empty")
        if self.source_call_index < 1:
            raise ValueError("source_call_index must be positive")
        fields = (
            ("total_input_tokens", self.total_input_tokens, self.validity.total_input),
            (
                "cached_input_tokens",
                self.cached_input_tokens,
                self.validity.cached_input,
            ),
            (
                "cache_creation_input_tokens",
                self.cache_creation_input_tokens,
                self.validity.cache_creation,
            ),
        )
        for name, value, valid in fields:
            if valid != (value is not None):
                raise ValueError(f"{name} and its validity bit disagree")
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if (
            self.total_input_tokens is not None
            and self.cached_input_tokens is not None
            and self.cached_input_tokens > self.total_input_tokens
        ):
            raise ValueError("cached input cannot exceed total input")
        if len(self.raw_usage_sha256) != 64:
            raise ValueError("raw_usage_sha256 must be a SHA-256 hex digest")

    @property
    def normalized_reuse(self) -> float | None:
        if self.total_input_tokens is None or self.cached_input_tokens is None:
            return None
        return self.cached_input_tokens / max(self.total_input_tokens, 1)

    @classmethod
    def unavailable(cls, provider: str, source_call_index: int) -> "CacheUsageReport":
        from .canonical import sha256_json

        return cls(
            provider=provider,
            source_call_index=source_call_index,
            total_input_tokens=None,
            cached_input_tokens=None,
            cache_creation_input_tokens=None,
            validity=FieldValidity(False, False, False),
            raw_usage_sha256=sha256_json(
                {"absorbing": True, "source_call_index": source_call_index}
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "source_call_index": self.source_call_index,
            "total_input_tokens": self.total_input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "normalized_reuse": self.normalized_reuse,
            "validity": self.validity.as_dict(),
            "raw_usage_sha256": self.raw_usage_sha256,
        }
