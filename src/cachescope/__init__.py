"""Public CacheScope method surface."""

from .cost_certificate import (
    CostCertificateConfig,
    ProviderCostCertificate,
    provider_cost_certificate,
)
from .normalize import ProviderUsageNormalizer
from .render import BinConfig, CacheReportRenderer, RenderedObservation
from .safe_memory_boundary import (
    BoundaryCalibration,
    PlacementCertificate,
    SafeBoundaryConfig,
    SafeBoundaryTransition,
    SafePlacementAction,
    SafePlacementDecision,
    SafePlacementReason,
    SafeTodoMemoryBoundary,
    TodoUpdateClass,
    classify_todo_update,
    conservative_shadow_token_upper_bound,
    placement_certificate,
)
from .selective_materialization import TodoCandidate, TodoItem
from .types import Arm, CacheUsageReport, FieldValidity

__all__ = [
    "Arm",
    "BinConfig",
    "BoundaryCalibration",
    "CacheReportRenderer",
    "CacheUsageReport",
    "CostCertificateConfig",
    "FieldValidity",
    "PlacementCertificate",
    "ProviderCostCertificate",
    "ProviderUsageNormalizer",
    "RenderedObservation",
    "SafeBoundaryConfig",
    "SafeBoundaryTransition",
    "SafePlacementAction",
    "SafePlacementDecision",
    "SafePlacementReason",
    "SafeTodoMemoryBoundary",
    "TodoCandidate",
    "TodoItem",
    "TodoUpdateClass",
    "classify_todo_update",
    "conservative_shadow_token_upper_bound",
    "placement_certificate",
    "provider_cost_certificate",
]

__version__ = "0.1.0"
