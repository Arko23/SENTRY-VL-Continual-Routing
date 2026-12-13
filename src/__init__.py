"""SENTRY-VL v2.3 research package: risk-controlled task-free continual VLM routing."""

from .lco_b2n_gate import (
    LCOBaseNovelGate,
    LCOFoldRecord,
    compute_semantic_text_margin,
    partition_base_classes_lco,
    predict_leak_free_phase4_margin,
)
from .metrics import (
    BootstrapCI,
    compute_gb2n_metrics,
    compute_xtail_metrics,
    decompose_routing_errors,
    harmonic_mean,
    paired_bootstrap_ci,
)
from .open_world_safety import (
    OpenWorldSafetyEvaluator,
    compute_ood_detection_metrics,
    compute_risk_coverage_curve,
    mcm_confidence_score,
    phase4_domain_mean_cosine_score,
)
from .rail_baseline import AnalyticRAILModel, RAILConfig
from .selective_routing import (
    CalibratedSelectiveRouter,
    ExpertSignature,
    FusionOutput,
    RoutingOutput,
    SupportCalibrationSplit,
    crossfit_expert_signature,
    fuse_expert_probabilities,
    split_support_for_calibration,
)
from .vocab_filter import (
    VocabAuditReport,
    assert_ood_dataset_allowed,
    normalize_class_label,
    sanitize_ood_vocabulary,
)

__all__ = [
    "AnalyticRAILModel",
    "BootstrapCI",
    "CalibratedSelectiveRouter",
    "ExpertSignature",
    "FusionOutput",
    "LCOBaseNovelGate",
    "LCOFoldRecord",
    "OpenWorldSafetyEvaluator",
    "RAILConfig",
    "RoutingOutput",
    "SupportCalibrationSplit",
    "VocabAuditReport",
    "assert_ood_dataset_allowed",
    "compute_gb2n_metrics",
    "compute_ood_detection_metrics",
    "compute_risk_coverage_curve",
    "compute_semantic_text_margin",
    "compute_xtail_metrics",
    "crossfit_expert_signature",
    "decompose_routing_errors",
    "fuse_expert_probabilities",
    "harmonic_mean",
    "mcm_confidence_score",
    "normalize_class_label",
    "paired_bootstrap_ci",
    "partition_base_classes_lco",
    "phase4_domain_mean_cosine_score",
    "predict_leak_free_phase4_margin",
    "sanitize_ood_vocabulary",
    "split_support_for_calibration",
]
