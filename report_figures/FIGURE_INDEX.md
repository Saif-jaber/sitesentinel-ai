SiteSentinel figure index

These are the figures used in the write-up. scripts/generate_report_figures.py
rebuilds them from the project outputs and labels. Do not use test_frozen for
tuning or selection. Counts from the independent videos are operational
observations, not human-verified accuracy.

fig01_dataset_inventory.png shows dataset size by split. PPE has 15,500 images
and the person set has 13,017. The numbers come from the dataset folders and YOLO
label files. It is a quick way to show scale early in the report. Source:
datasets/ppe/ and datasets/construction_person_clean_v1/.

fig02_ppe_class_distribution.png shows PPE boxes by class and split. Helmet
dominates, while head and vest are much smaller. This is the figure for class
imbalance. Source: datasets/ppe/*/labels/.

fig03_person_source_split.png shows where the person images came from, with the
scene-grouped splits. TU Dresden supplies 12,017 images and Ultralytics
Construction PPE supplies 1,000. Splits follow scenes instead of random images.
The small Ultralytics validation slice has no value label because of space; its
total is 1,000. Source:
datasets/construction_person_clean_v1/dataset_manifest.csv.

fig04_ppe_samples.png draws PPE labels on training images. The colours separate
helmet, head, and vest. It is a quick check that the boxes line up with the
objects. Source: datasets/ppe/train/images/ and labels/.

fig05_person_samples.png does the same for person labels on validation images.
Source: datasets/construction_person_clean_v1/images/val/ and labels/val/.

fig06_box_height_distributions.png shows object scale as a share of image height,
with medians marked by dashed lines. PPE training boxes and person validation
boxes are shown together. It supports the small-object discussion. Source: PPE
training labels and person validation labels.

fig07_person_recall_by_condition.png shows person recall on val_hard at
confidence 0.35 for 640, 960, and 1280 px, split by height and box area. The
under 32 px height bucket has 1 ground-truth box and the small-area bucket has 5,
so read those bars as diagnostics rather than stable estimates. Source:
outputs/final_person_evaluation/results.csv.

fig08_model_selection.png shows model and resolution choice on val_hard. Baseline
960 won. It improves mAP over 640 without the latency of 1280, and V2 does not
beat the baseline. This is the core selection evidence. Source:
outputs/final_person_evaluation/results.json, rows.

fig09_person_operating_point.png shows precision, recall, and F1 at confidence
0.35 for the baseline person detector at 640, 960, and 1280 px. It shows the
operating-point trade-off. Source:
outputs/final_person_evaluation/results.csv.

fig10_latency_scaling.png shows detector-only median latency per image on 16
val_hard images, batch 8, RTX 4070 Laptop GPU, normal high-clock state. Tiled and
hybrid rows are diagnostics, not production settings. Do not present this as
end-to-end video FPS. Source:
outputs/final_performance/PERFORMANCE_NOTES.md and the latency records.

fig11_ppe_training_curves.png shows PPE training history over 10 epochs. The run
resumed from last.pt with AdamW, batch 8, image size 640, and seed 42. The
validation curves are for checkpoint monitoring, not a held-out test claim.
Source: runs/site_sentinel/yolov8n_ppe/results.csv.

fig12_ppe_pr_curve.png is the precision-recall curve from the PPE training run.
The all-class validation mAP50 shown is 0.919. This is a training artefact, not
the test operating point. The strict clean retrained test at confidence 0.25
reported mAP50 0.8744. See fig13 to fig15 for pre-dedup diagnostics and fig30 to
fig31 for the clean headline result. Source:
runs/site_sentinel/yolov8n_ppe/BoxPR_curve.png.

fig13_ppe_confusion_matrix.png is the PPE confusion matrix on the original
pre-dedup test split at confidence 0.25 and IoU 0.5, with raw box counts. The
background row holds predictions made on background, not ground-truth background
boxes. It is a diagnostic, not the clean headline result. Source:
outputs/phase7_evaluation/error_analysis/confusion_matrix_conf025.png.

fig13b_ppe_confusion_matrix_normalized.png is the same matrix, row-normalised, so
the classes are easier to compare. Source:
outputs/phase7_evaluation/error_analysis/confusion_matrix_conf025_normalized.png.

fig14_ppe_error_breakdown.png shows the original pre-dedup PPE test errors at
confidence 0.25. There are 9,708 true positives, 1,113 missed boxes, 41
misclassified boxes, and 1,724 false positives. The false positives are 1,683
background errors and 41 class-confusion errors. Of the background errors, 233
are duplicates and 1,450 are other background errors. The categories do not
overlap, and all counts are box-level. Use fig31 for the strict clean headline
metrics. Source:
outputs/phase7_evaluation/error_analysis/error_counts_by_class.csv and
error_summary.json.

fig15_ppe_recall_conditions.png shows PPE test recall by box area, scene
crowding, and overlap at confidence 0.25 on the original pre-dedup split.
Low-support buckets are diagnostic only, especially head overlapped with 4
ground-truth boxes and vest overlapped with 45. Source:
outputs/phase7_evaluation/error_analysis/area_bucket_metrics.csv,
crowded_metrics.csv, and overlap_metrics.csv.

fig16_ppe_error_examples.png shows selected PPE error cases from the original
test split: misses, false positives, duplicates, and occlusion or overlap. These
were chosen as illustrations, not sampled at random, so they are not an
error-rate estimate. Source: outputs/phase7_evaluation/error_analysis/examples/.

fig17_recovery_tracking_tradeoffs.png shows recovery and tracking trade-offs on
five independent videos, 8,609 processed frames. Baseline runs at 12.85 FPS with
66 continuity events. Person 960 runs at 12.35 FPS with 64 events. Hybrid 640
drops to 5.36 FPS with 124 events. The counts are operational detections without
human ground truth, and hybrid is not the production choice. Source:
outputs/phase12_person_recovery/aggregate.csv.

fig18_stage_timings.png shows mean frame-stage timing on Phase 6 simulated clips
at 448 to 480 px. Mean total frame times are 28.0 ms, 28.0 ms, and 30.9 ms for
the three conditions, with detection taking most of the time. These are simulated
low-resolution clips, not the production workload, so do not present them as
end-to-end FPS. Source:
outputs/phase7_evaluation/performance/video_stage_summary.csv.

fig19_pipeline_diagram.png shows the inference pipeline. Both detectors run on
every decoded frame. Person boxes get ByteTrack IDs. PPE detections stay
untracked and are associated to people before the evidence gates. This is the
method overview. Source: the implementation under src/ and
scripts/generate_report_figures.py.

fig20_system_architecture.png shows the local dashboard architecture: React
dashboard, Starlette API, single-worker JobManager, CombinedDetector, and a local
run store. It is a local demonstration stack, not a deployed multi-user service,
and processing is serialised through one worker. Source: the implementation
under src/ and scripts/generate_report_figures.py.

fig21_evaluation_protocol.png shows the evaluation and selection protocol. PPE
architecture choice uses strict clean validation only after both checkpoints
were retrained on the clean train split, and the 2,155-image clean test was
scored once after selection. The original 2,751-image PPE test is retained as a
diagnostic. Person model choice uses val_hard only, and test_frozen is not used
for tuning or selection. The independent videos provide operational evidence
without human ground truth. Source: project evaluation records and
scripts/generate_report_figures.py.

fig30_ppe_dedup_audit.png shows the PPE strict duplicate audit and clean
retrained re-selection. The SHA-256 plus dHash pass at ≤5 bits found 221 exact
groups and 1,438 near-duplicate groups. It removed 911 train and 1,125 val/test
images, leaving 9,088 clean train, 2,221 clean val, and 2,155 clean test images,
with 0 residual cross-split near pairs. Both checkpoints were retrained on the
clean train split; the clean validation comparison retained yolov8n_ppe because
it led on both mAP50-95 (0.6396 vs 0.6386) and fixed-threshold F1 (0.8575 vs
0.8545). Source: outputs/final_ppe_dedup/dedup_audit.json,
validation_results.csv, selection.json, and test_results.json.

fig31_ppe_clean_vs_legacy.png compares the legacy pre-dedup PPE test with the
strict clean 2,155-image test for the retrained yolov8n_ppe checkpoint. Fixed
confidence 0.25 / IoU 0.50 precision, recall, and F1 are compared with standard
confidence 0.001 mAP50-95. Both checkpoints were retrained after strict dedup,
and residual cross-split near pairs at dHash ≤5 are zero. Source:
outputs/final_ppe_dedup/test_results.json and
outputs/phase8_5_robustness/second_ppe/comparison/comparison.json.

fig22_video_inventory.png shows the independent videos used for operational
checks. Five clips, 8,609 frames in total, with different viewpoints,
resolutions, lighting, and crowd density. No human ground truth is available for
them. Source: outputs/phase12_person_recovery/summary.csv.

fig23_dashboard_ui.png is the local dashboard while analysing vid2. The selected
frame shows 12 uncertain PPE tracks and no potential PPE alerts. The interface
still uses the PPE Guard working title. This is a UI screenshot, not accuracy
evidence and not a deployed multi-user service. Source: local dashboard
screenshot, with a copy at report_figures/fig23_dashboard_ui.png.

The six qualitative strips compare baseline, person 960, tile 640 guarded, and
hybrid 640. They work best in an appendix or as backup slides; the panel labels
are small at report width.

fig24_qual_dashboard_frame332.jpg is dashboard frame 332 on a site with an
excavator. Hybrid adds extra low-confidence person candidates. The counts are
operational, not verified true positives. Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/dashboard_frame332_comparison.jpg.

fig25_qual_vid1_frame1103.jpg is video 1, frame 1103. Tiled and hybrid add person
candidates that the baseline does not show. There is no human ground truth for
those candidates. Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/vid1_frame1103_comparison.jpg.

fig26_qual_vid2_frame197.jpg is video 2, frame 197. The baseline misses distant
rooftop workers, and the recovery variants find more candidates, with hybrid
adding the most. Without ground truth, some of those may be false positives.
Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/vid2_frame197_comparison.jpg.

fig27_qual_vid3_frame152.jpg is video 3, frame 152. A hard scene for scale and
occlusion, with a worker on the bridge structure and people below. No ground
truth, so use it as a failure-mode illustration. Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/vid3_frame152_comparison.jpg.

fig28_qual_vid3_frame426.jpg is video 3, frame 426. The recovery variants add
detections around workers and motorcycles in a cluttered scene. No ground truth,
so the candidate counts are not accuracy. Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/vid3_frame426_comparison.jpg.

fig29_qual_vid4_frame453.jpg is video 4, frame 453, at night. Hybrid recovers
extra candidates in low light. Without ground truth, some night-time detections
may be false positives. Source:
outputs/phase12_person_recovery/VISUAL_COMPARISONS/vid4_frame453_comparison.jpg.

Do not claim

Do not present fig12 as a test-set result. Do not present fig13 to fig16 or fig14
as clean headline PPE results; they are pre-dedup diagnostics. Use fig30 and
fig31 for the strict clean retrained PPE result. Do not present fig18 as production
throughput. Do not present fig17 or fig24 to fig29 as human-verified accuracy.
The dashboard is not a deployed or multi-user service. Do not claim confirmed PPE
violations, worker identity, live-camera support, RTSP support, edge deployment,
or real-time performance.
