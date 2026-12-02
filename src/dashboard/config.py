"""Dashboard runtime configuration and analysis-profile definitions."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from src.association import AssociationConfig
from src.detection import DetectionConfig
from src.video.temporal import TemporalConfig
from src.video.types import VideoConfig
from src.violation import ViolationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class AnalysisProfile:
    key: str
    label: str
    description: str
    experimental: bool
    experimental_detector: bool = False
    caveat: str = ""


PROFILES: dict[str, AnalysisProfile] = {
    "production": AnalysisProfile(
        key="production",
        label="Production baseline",
        description=(
            "The validated production configuration: YOLOv8n person detection "
            "at 960, the production PPE checkpoint at 640, ByteTrack, and the "
            "fixed temporal alert policy."
        ),
        experimental=False,
    ),
    "ppe_crop": AnalysisProfile(
        key="ppe_crop",
        label="PPE crop (experimental)",
        description=(
            "Adds padded per-person PPE crops on top of the production "
            "baseline. This is a review aid only and has not been validated "
            "against human labels."
        ),
        experimental=True,
        experimental_detector=True,
        caveat=(
            "Experimental: crop inference can create duplicate or unsupported "
            "PPE evidence. Do not treat its alerts as validated accuracy."
        ),
    ),
}

DEFAULT_PROFILE = "production"


def output_root() -> Path:
    return Path(os.environ.get("SITESENTINEL_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT))


def dashboard_root() -> Path:
    return output_root() / "dashboard"


def profiles() -> list[AnalysisProfile]:
    return list(PROFILES.values())


def get_profile(key: str) -> AnalysisProfile:
    try:
        return PROFILES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown analysis profile: {key}") from exc


def build_configs(
    profile_key: str = DEFAULT_PROFILE,
) -> tuple[
    DetectionConfig,
    AssociationConfig,
    ViolationConfig,
    TemporalConfig,
    VideoConfig,
]:
    profile = get_profile(profile_key)
    detection = DetectionConfig(person_imgsz=960, ppe_imgsz=640)
    if profile.experimental_detector:
        detection = DetectionConfig(
            person_conf=0.35,
            ppe_conf=0.25,
            person_imgsz=960,
            ppe_imgsz=640,
        )
    return (
        detection,
        AssociationConfig(),
        ViolationConfig(),
        TemporalConfig(),
        VideoConfig(
            tracker="bytetrack.yaml",
            frame_skip=1,
            max_processed_frames=0,
            resize_width=0,
            save_annotated=True,
            save_frames_json=False,
        ),
    )


def configuration_payload(profile_key: str = DEFAULT_PROFILE) -> dict:
    profile = get_profile(profile_key)
    (
        detection,
        association,
        violation,
        temporal,
        video,
    ) = build_configs(profile_key)
    return {
        "profile": profile.key,
        "profile_label": profile.label,
        "experimental": profile.experimental,
        "profile_caveat": profile.caveat,
        "tracker": video.tracker,
        "detection": asdict(detection),
        "association": asdict(association),
        "violation": asdict(violation),
        "temporal": temporal.to_dict(),
        "video": video.to_dict(),
    }


def build_detector(profile_key: str = DEFAULT_PROFILE):
    profile = get_profile(profile_key)
    if not profile.experimental_detector:
        return None
    from src.dashboard.experimental import PPECropDetector

    detection, *_ = build_configs(profile_key)
    return PPECropDetector(detection)
