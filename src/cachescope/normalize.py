"""Provider-specific usage normalization with explicit missingness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .canonical import sha256_json, to_plain
from .types import CacheUsageReport, FieldValidity


_MISSING = object()


def _nested(mapping: Mapping[str, Any], *path: str) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return _MISSING
        current = current[key]
    return current


def _first(
    mapping: Mapping[str, Any], paths: Sequence[tuple[str, ...]]
) -> tuple[bool, int | None]:
    for path in paths:
        value = _nested(mapping, *path)
        if value is _MISSING:
            continue
        if value is None:
            return False, None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"usage field {'.'.join(path)} must be numeric or null")
        integer = int(value)
        if integer != value or integer < 0:
            raise ValueError(
                f"usage field {'.'.join(path)} must be a non-negative integer"
            )
        return True, integer
    return False, None


class ProviderUsageNormalizer:
    """Normalize raw OpenAI, Anthropic, or Letta usage objects.

    The caller supplies the provider family because the meaning of input-token
    totals differs across providers. The normalizer never guesses a missing
    field and never treats ``None`` as a measured zero.
    """

    @staticmethod
    def normalize(provider: str, raw: Any, source_call_index: int) -> CacheUsageReport:
        plain = to_plain(raw)
        if not isinstance(plain, Mapping):
            raise TypeError("raw usage must serialize to a mapping")
        usage = plain.get("usage", plain)
        if not isinstance(usage, Mapping):
            raise TypeError("usage must be a mapping")

        family = provider.strip().lower().replace("_", "-")
        if "anthropic" in family or family in {"claude", "bedrock-claude"}:
            total, cached, creation, validity = ProviderUsageNormalizer._anthropic(
                usage
            )
        elif "openai" in family or family in {"azure", "letta"}:
            total, cached, creation, validity = ProviderUsageNormalizer._openai(usage)
        else:
            raise ValueError(f"unsupported provider family: {provider}")

        return CacheUsageReport(
            provider=provider,
            source_call_index=source_call_index,
            total_input_tokens=total,
            cached_input_tokens=cached,
            cache_creation_input_tokens=creation,
            validity=validity,
            raw_usage_sha256=sha256_json(usage),
        )

    @staticmethod
    def _openai(
        usage: Mapping[str, Any],
    ) -> tuple[int | None, int | None, int | None, FieldValidity]:
        total_valid, total = _first(
            usage,
            (("input_tokens",), ("prompt_tokens",)),
        )
        cached_valid, cached = _first(
            usage,
            (
                ("cached_input_tokens",),
                ("input_tokens_details", "cached_tokens"),
                ("prompt_tokens_details", "cached_tokens"),
            ),
        )
        creation_valid, creation = _first(
            usage,
            (
                ("cache_write_tokens",),
                ("input_tokens_details", "cache_write_tokens"),
                ("prompt_tokens_details", "cache_creation_tokens"),
            ),
        )
        return (
            total,
            cached,
            creation,
            FieldValidity(total_valid, cached_valid, creation_valid),
        )

    @staticmethod
    def _anthropic(
        usage: Mapping[str, Any],
    ) -> tuple[int | None, int | None, int | None, FieldValidity]:
        ordinary_valid, ordinary = _first(
            usage,
            (("input_tokens",), ("prompt_tokens",)),
        )
        cached_valid, cached = _first(
            usage,
            (
                ("cache_read_input_tokens",),
                ("cached_input_tokens",),
                ("prompt_tokens_details", "cache_read_tokens"),
            ),
        )
        creation_valid, creation = _first(
            usage,
            (
                ("cache_creation_input_tokens",),
                ("cache_write_tokens",),
                ("prompt_tokens_details", "cache_creation_tokens"),
            ),
        )

        total_valid = ordinary_valid and cached_valid and creation_valid
        total = None
        if total_valid:
            assert ordinary is not None and cached is not None and creation is not None
            total = ordinary + cached + creation
        return (
            total,
            cached,
            creation,
            FieldValidity(total_valid, cached_valid, creation_valid),
        )
