"""Reusable worker-to-PPE association package for SiteSentinel AI (Phase 4)."""

from .matcher import (
    PPE_CLASSES,
    STATUS_ASSOCIATED,
    STATUS_NOT_ASSOCIATED,
    STATUS_UNCERTAIN,
    AssociationConfig,
    AssociationLink,
    Box,
    DetectionRecord,
    DuplicatePerson,
    GeometryMetrics,
    ImageAssociationResult,
    PersonRecord,
    WorkerAssociation,
    aggregate_stats,
    associate_image,
    score_candidate,
    summary_rows,
    unique_stems,
)
from .loader import load_association_results
from .output import read_association_json, write_association_outputs
from .visualization import render_association, save_association_images

__all__ = [
    "PPE_CLASSES",
    "STATUS_ASSOCIATED",
    "STATUS_NOT_ASSOCIATED",
    "STATUS_UNCERTAIN",
    "AssociationConfig",
    "AssociationLink",
    "Box",
    "DetectionRecord",
    "DuplicatePerson",
    "GeometryMetrics",
    "ImageAssociationResult",
    "PersonRecord",
    "WorkerAssociation",
    "aggregate_stats",
    "associate_image",
    "load_association_results",
    "read_association_json",
    "render_association",
    "save_association_images",
    "score_candidate",
    "summary_rows",
    "unique_stems",
    "write_association_outputs",
]
