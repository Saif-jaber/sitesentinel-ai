"""Reusable person + PPE detection package for SiteSentinel AI (Phase 3)."""

from .pipeline import (
    COCO_PERSON_CLASS_ID,
    IMAGE_EXTENSIONS,
    PPE_CLASS_NAMES,
    CombinedDetector,
    Detection,
    DetectionConfig,
    DetectionError,
    ImageDetectionResult,
    InvalidImageError,
    ModelLoadError,
    UnsupportedImageError,
    resolve_device,
    write_outputs,
)

__all__ = [
    "COCO_PERSON_CLASS_ID",
    "IMAGE_EXTENSIONS",
    "PPE_CLASS_NAMES",
    "CombinedDetector",
    "Detection",
    "DetectionConfig",
    "DetectionError",
    "ImageDetectionResult",
    "InvalidImageError",
    "ModelLoadError",
    "UnsupportedImageError",
    "resolve_device",
    "write_outputs",
]
