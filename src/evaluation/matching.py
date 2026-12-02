"""Box matching and detection metrics for SiteSentinel evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

EPSILON = 1e-12


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1])
    )


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - intersection
    return intersection / union if union > EPSILON else 0.0


def box_contains(outer: Sequence[float], inner: Sequence[float]) -> float:
    area = box_area(inner)
    if area <= EPSILON:
        return 0.0
    x1 = max(float(outer[0]), float(inner[0]))
    y1 = max(float(outer[1]), float(inner[1]))
    x2 = min(float(outer[2]), float(inner[2]))
    y2 = min(float(outer[3]), float(inner[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / area


def height_bucket(height: float) -> str:
    if height < 32.0:
        return "under_32"
    if height <= 96.0:
        return "32_to_96"
    return "over_96"


def area_bucket(area: float) -> str:
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def is_edge_touching(
    box: Sequence[float],
    width: float,
    height: float,
    margin: float = 1.0,
) -> bool:
    return bool(
        float(box[0]) <= margin
        or float(box[1]) <= margin
        or float(box[2]) >= width - margin
        or float(box[3]) >= height - margin
    )


@dataclass
class MatchResult:
    gt: list[dict] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)


def match_image(
    gt_boxes: Iterable[dict],
    predictions: Iterable[dict],
    *,
    iou_threshold: float = 0.5,
    duplicate_iou: float = 0.75,
    class_agnostic: bool = False,
) -> MatchResult:
    """Greedy class-aware matching for one image.

    Each ground-truth box uses ``cls``, ``xyxy`` and optional ``ignore``.
    Each prediction uses ``cls``, ``conf`` and ``xyxy``.
    """
    ground_truth = [
        {
            **box,
            "matched": False,
            "match_prediction_index": None,
            "match_iou": 0.0,
        }
        for box in gt_boxes
    ]
    preds = [
        {
            **box,
            "status": None,
            "match_gt_index": None,
            "match_iou": 0.0,
            "duplicate": False,
            "ignored": False,
        }
        for box in predictions
    ]
    preds.sort(
        key=lambda item: (
            -float(item.get("conf", 1.0)),
            float(item["xyxy"][0]),
            float(item["xyxy"][1]),
        )
    )

    for pred_index, pred in enumerate(preds):
        for earlier in preds[:pred_index]:
            if earlier["ignored"]:
                continue
            same_class = class_agnostic or int(earlier["cls"]) == int(pred["cls"])
            if same_class and box_iou(pred["xyxy"], earlier["xyxy"]) >= duplicate_iou:
                pred["duplicate"] = True
                break

        best_same_index = None
        best_same_iou = 0.0
        for gt_index, gt_box in enumerate(ground_truth):
            if gt_box["matched"]:
                continue
            if not class_agnostic and int(gt_box["cls"]) != int(pred["cls"]):
                continue
            value = box_iou(pred["xyxy"], gt_box["xyxy"])
            if value > best_same_iou:
                best_same_iou = value
                best_same_index = gt_index

        if best_same_index is not None and best_same_iou >= iou_threshold:
            gt_box = ground_truth[best_same_index]
            gt_box["matched"] = True
            gt_box["match_prediction_index"] = pred_index
            gt_box["match_iou"] = best_same_iou
            pred["match_gt_index"] = best_same_index
            pred["match_iou"] = best_same_iou
            if bool(gt_box.get("ignore", False)):
                pred["ignored"] = True
                pred["status"] = "ignored"
            else:
                pred["status"] = "tp"
            continue

        best_other_index = None
        best_other_iou = 0.0
        for gt_index, gt_box in enumerate(ground_truth):
            if gt_box["matched"]:
                continue
            value = box_iou(pred["xyxy"], gt_box["xyxy"])
            if value > best_other_iou:
                best_other_iou = value
                best_other_index = gt_index

        if best_other_index is not None and best_other_iou >= iou_threshold:
            gt_box = ground_truth[best_other_index]
            gt_box["matched"] = True
            gt_box["match_prediction_index"] = pred_index
            gt_box["match_iou"] = best_other_iou
            pred["match_gt_index"] = best_other_index
            pred["match_iou"] = best_other_iou
            if bool(gt_box.get("ignore", False)):
                pred["ignored"] = True
                pred["status"] = "ignored"
            else:
                pred["status"] = "cross_class"
            continue

        pred["status"] = "fp"

    for pred in preds:
        pred["duplicate"] = bool(
            pred["duplicate"] and pred["status"] in {"fp", "cross_class"}
        )

    return MatchResult(gt=ground_truth, predictions=preds)


@dataclass
class DetectionCounts:
    gt: int = 0
    predictions: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    missed: int = 0
    cross_class: int = 0
    duplicate_fp: int = 0
    ignored_gt: int = 0
    ignored_predictions: int = 0

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        precision = self.precision
        recall = self.recall
        return (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

    def to_dict(self) -> dict:
        return {
            "gt": self.gt,
            "predictions": self.predictions,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "missed": self.missed,
            "cross_class": self.cross_class,
            "duplicate_fp": self.duplicate_fp,
            "ignored_gt": self.ignored_gt,
            "ignored_predictions": self.ignored_predictions,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


def _empty_counts() -> DetectionCounts:
    return DetectionCounts()


def detection_metrics(
    frames: Iterable[dict],
    *,
    iou_threshold: float = 0.5,
    duplicate_iou: float = 0.75,
    class_names: Sequence[str] | None = None,
) -> dict:
    """Compute matched detection counts over frames.

    Each frame is a mapping with ``gt`` and ``predictions``. Ground-truth
    boxes may include ``ignore=True`` to exclude unlabelable regions.
    """
    names = list(class_names or ())
    per_class: dict[str, DetectionCounts] = defaultdict(_empty_counts)
    overall = _empty_counts()

    for frame in frames:
        result = match_image(
            frame.get("gt", []),
            frame.get("predictions", []),
            iou_threshold=iou_threshold,
            duplicate_iou=duplicate_iou,
        )
        for gt_box in result.gt:
            name = _class_name(gt_box, names)
            counts = per_class[name]
            counts.gt += 1
            overall.gt += 1
            if bool(gt_box.get("ignore", False)):
                counts.ignored_gt += 1
                overall.ignored_gt += 1
                continue
            if not gt_box["matched"]:
                counts.fn += 1
                counts.missed += 1
                overall.fn += 1
                overall.missed += 1

        for pred in result.predictions:
            name = _class_name(pred, names)
            counts = per_class[name]
            counts.predictions += 1
            overall.predictions += 1
            if pred["ignored"]:
                counts.ignored_predictions += 1
                overall.ignored_predictions += 1
                continue
            if pred["status"] == "tp":
                counts.tp += 1
                overall.tp += 1
            elif pred["status"] == "cross_class":
                counts.fp += 1
                counts.cross_class += 1
                counts.duplicate_fp += int(pred["duplicate"])
                overall.fp += 1
                overall.cross_class += 1
                overall.duplicate_fp += int(pred["duplicate"])
            else:
                counts.fp += 1
                counts.duplicate_fp += int(pred["duplicate"])
                overall.fp += 1
                overall.duplicate_fp += int(pred["duplicate"])

    payload = {
        name: counts.to_dict()
        for name, counts in sorted(per_class.items())
    }
    payload["overall"] = overall.to_dict()
    return payload


def _class_name(box: dict, class_names: Sequence[str]) -> str:
    if "class_name" in box:
        return str(box["class_name"])
    class_id = int(box.get("cls", 0))
    if 0 <= class_id < len(class_names):
        return str(class_names[class_id])
    return str(class_id)


def average_precision(
    frames: Iterable[dict],
    class_id: int,
    *,
    iou_threshold: float = 0.5,
    class_name: str | None = None,
) -> float:
    """All-point interpolated average precision for one class."""
    gt_by_frame: dict[int, list[dict]] = {}
    predictions: list[tuple[float, int, dict]] = []

    for frame_index, frame in enumerate(frames):
        gt_boxes = [
            box
            for box in frame.get("gt", [])
            if int(box.get("cls", -1)) == int(class_id)
            and not bool(box.get("ignore", False))
        ]
        gt_by_frame[frame_index] = [
            {**box, "matched": False} for box in gt_boxes
        ]
        for pred in frame.get("predictions", []):
            if int(pred.get("cls", -1)) != int(class_id):
                continue
            predictions.append(
                (float(pred.get("conf", 1.0)), frame_index, pred)
            )

    total_gt = sum(len(boxes) for boxes in gt_by_frame.values())
    if total_gt == 0 or not predictions:
        return 0.0

    predictions.sort(key=lambda item: item[0], reverse=True)
    true_positives = 0
    false_positives = 0
    rows: list[tuple[float, float]] = []
    for confidence, frame_index, pred in predictions:
        best_index = None
        best_iou = 0.0
        for index, gt_box in enumerate(gt_by_frame[frame_index]):
            if gt_box["matched"]:
                continue
            value = box_iou(pred["xyxy"], gt_box["xyxy"])
            if value > best_iou:
                best_iou = value
                best_index = index
        if best_index is not None and best_iou >= iou_threshold:
            gt_by_frame[frame_index][best_index]["matched"] = True
            true_positives += 1
        else:
            false_positives += 1
        precision = true_positives / (true_positives + false_positives)
        recall = true_positives / total_gt
        rows.append((recall, precision))

    rows.sort(key=lambda item: item[0])
    previous_recall = 0.0
    area = 0.0
    for recall, precision in rows:
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return max(0.0, min(1.0, area))


def mean_average_precision(
    frames: Iterable[dict],
    class_ids: Sequence[int],
    *,
    iou_thresholds: Sequence[float] = (0.5,),
) -> dict:
    frame_list = list(frames)
    payload: dict[str, object] = {}
    for class_id in class_ids:
        values = [
            average_precision(
                frame_list,
                int(class_id),
                iou_threshold=float(threshold),
            )
            for threshold in iou_thresholds
        ]
        payload[str(class_id)] = {
            "ap": {
                f"{threshold:.2f}": round(value, 6)
                for threshold, value in zip(iou_thresholds, values)
            },
            "map": round(sum(values) / len(values), 6) if values else 0.0,
        }
    if class_ids:
        per_class_maps = [
            float(payload[str(class_id)]["map"]) for class_id in class_ids
        ]
        payload["overall"] = {
            "map": round(
                sum(per_class_maps) / len(per_class_maps), 6
            )
            if per_class_maps
            else 0.0
        }
    return payload


def recall_by_group(
    frames: Iterable[dict],
    group_key,
    *,
    iou_threshold: float = 0.5,
    class_id: int | None = None,
) -> dict:
    groups: dict[str, dict] = defaultdict(
        lambda: {"gt": 0, "tp": 0, "recall": 0.0}
    )
    for frame in frames:
        result = match_image(
            frame.get("gt", []),
            frame.get("predictions", []),
            iou_threshold=iou_threshold,
        )
        for gt_box in result.gt:
            if bool(gt_box.get("ignore", False)):
                continue
            if class_id is not None and int(gt_box.get("cls", -1)) != class_id:
                continue
            key = str(group_key(gt_box, frame))
            groups[key]["gt"] += 1
            if gt_box["matched"]:
                groups[key]["tp"] += 1
    payload = {}
    for key, counts in sorted(groups.items()):
        gt = int(counts["gt"])
        tp = int(counts["tp"])
        payload[key] = {
            "gt": gt,
            "tp": tp,
            "recall": round(tp / gt, 6) if gt else 0.0,
        }
    return payload
