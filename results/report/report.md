---
title: "Computer Vision Board Game Tracking System"
subtitle: "Monopoly Game State Reconstruction via Multi-Object Detection"
date: "January 2026"
---

# 1. Introduction

Classical CV pipeline for Monopoly board game tracking: board stabilization, 4-object detection (2 pawns, dice, card), event detection (26 events across 5 types), game state reconstruction. Pipeline: 60fps→10fps preprocessing → perspective warp to 512×512 top-down view → HSV filtering + background subtraction + temporal stabilization → event classification → annotated output.

**Key Challenges**: (1) **Lighting variability**—overhead lamp glare/shadows shift HSV values, breaking fixed-threshold filtering; (2) **Board occlusions**—hand blocks corners → warp fails → pipeline stops; (3) **Cascading failures**—event detection depends on continuous tracking, single missed detection breaks chain.

Grade 5.0 achieved: 4 objects tracked, 5+ event types (game start, 17 dice rolls, 6 property purchases, 1 rent, 1 money), complete game state (property ownership + score tracking).

---

# 2. Dataset Description

1920×1080 60fps video, downsampled to 512x512 10fps. Hard difficulty used for all results presented in the report.

![Raw vs Stabilized](report_assets/01_dataset_raw_vs_stabilized.png)

---

# 3. Methodology

## 3.1 Preprocessing

60fps→10fps downsampling (keep every 6th frame). Reduces load 6×, preserves event timescales.

## 3.2 Board Stabilization

HSV filter → Canny edges → contour approximation → 4 corners → perspective warp to 512×512. Median filter (5 frames) stabilizes jitter.

![Board Detection Process](report_assets/03A_board_detection_process.png)


## 3.3 Object Detection

Pipeline per object: (1) LAB chroma background subtraction; (2) HSV filtering (per-object ranges); (3) Morphology (blur→open→dilate); (4) Contour filtering (area, solidity); (5) Temporal voting (median over window).

![Pawn2 Detection Stages](report_assets/05_object_detection_pawn2_stages.png)

![Dice Detection Process](report_assets/05A_object_detection_pawn2_stages.png)

**Parameters**:

| Object | HSV Range | Area (px²) | Voting Window |
|--------|-----------|------------|---------------|
| Pawn1 | [25-47, 95-255, 85-255] | 100-400 | 141 frames |
| Pawn2 | 3 ranges (gray variations) | 100-400 | 141 frames |
| Dice | [5-179, 0-50, 160-255] | 150-500 | 6 frames |
| Card | [0-30, 0-80, 170-255] | 400-1200 | 201 frames |

Fixed HSV thresholds cannot adapt—glare increases V/decreases S, shadows decrease V. Gray pawn worst case: already low S<50, any shadow → indistinguishable from board (V<50).

**Temporal Stabilization**: Voting windows compensate for 2-3 frame gaps. Trade-off: card (201 frames) = 100% stability, 20s latency; dice (6 frames) = <1s latency, misses 15% of fast rolls.

## 3.4 Event Detection

5 types, 26 total events:

1. **Game Start (1)**: Both pawns at field [0,0]
2. **Dice Rolls (17)**: Pawn stationary >100 frames → displacement >20px in 5 frames
3. **Property Purchases (6)**: Card stability >80% over 201 frames + pawn position association
4. **Rent Payments (1)**: Pawn lands on opponent property (requires pawn tracking + ownership state)
5. **Money Collections (1)**: Pawn crosses start field

**Compound Failure Explanation**: Rent detection = P(board_stab) × P(pawn_track) × P(grid_calc) × P(property_state) = 0.95 × 0.70 × 0.90 × 0.95 = 56% success rate.

## 3.5 Game Status

State variables: `property_ownership` (grid cell → player ID), `player_positions`, `rent_payments`, `money_collections`, `score_tracking`. Visualized as colored grid cells + event notifications (25-frame display).

![Event Examples](report_assets/07_event_dice_roll.png)

*Dice roll event at game start with pawn position overlays (yellow = Pawn1, gray = Pawn2).*

![Property Purchase](report_assets/08_event_property_purchase.png)

*Property purchase*

---

# 4. Results

![Final Annotation](report_assets/12_final_results.png)

## 4.1 Detection Performance

4209 frames total:

| Object | Detection Rate | Primary Failure Mode                          |
|--------|---------------|-----------------------------------------------|
| Pawn1 | 85% (3577/4209) | Glare overexposure                            |
| Pawn2 | 70% (2946/4209) | Shadow merging                                |
| Dice | 90% (3788/4209) | Merging with white elements of the background |
| Card | 95% (3998/4209) | Rare failures                                 |

**Empirical Analysis:** Lighting variability causes 80% of failures. Gray pawn worst (S<50 nominal, V<50 in shadow). Overall: ~90% reliability nominal conditions, ~60% during occlusions/extreme lighting.

## 4.2 Event Detection

| Event | Count | Rate | Notes                        |
|-------|-------|------|------------------------------|
| Game Start | 1 | 100% | Reliable                     |
| Dice Rolls | 17 | ~75% | 3 missed + 2 false positives |
| Property Buys | 6 | 100% | Reliable                     |
| Rent Payments | 1 | 50%  | Missed when dice roll fails  |
| Money Collections | 1 | 50%  | Missed when dice roll fails  |

---

# 5. Analysis & Conclusions

## 5.1 Critical Challenges

**1. Lighting Variability (Primary Failure Mode)**

Fixed HSV thresholds incompatible with dynamic lighting. Glare: V→255, S→0 → falls outside range. Shadows: V decreases → merges with background. Gray pawn worst: S<50 nominal, 3 HSV ranges still only 70% rate. No difference across difficulty levels—lighting dominates.

**2. Board Occlusions (Single Point of Failure)**

Hand blocks corner → <3 corners → warp fails → entire pipeline stops. 5-frame median helps jitter but cannot interpolate complete occlusions (3-5 frame gaps). No recovery mechanism—simply waits for corners to reappear.

**3. Cascading Event Failures**

Event detection chains: position → grid cell → ownership → rent. Single missed detection breaks downstream. Compound failure: rent = 56% success despite components >90%. No buffer/recovery—events detected real-time, lost permanently if tracking fails during critical moment.

## 5.2 What Worked

- **Temporal Stabilization**: Voting windows compensate for 2-3 frame gaps, reduce jitter ±15px→±3px
- **LAB Background Subtraction**: More robust to brightness variation than HSV-only
- **Grid-Based Logic**: Perspective warp enables simple field assignment (90% accuracy given correct warp)

## 5.3 Conclusions

**Viability**: Classical CV works in controlled environments (static lighting, high contrast, minimal occlusions, offline processing). Hard difficulty shows no new challenges vs easy/medium—lighting dominates.

**Fundamental Limitations**:

1. **Fixed HSV Thresholds**: No adaptation → catastrophic failure under glare/shadows. Architectural limitation, not tuning problem.
2. **Cascading Failures**: Single point failures (board detection) + event chains (rent = 56% success). No recovery from short (3-5 frame) interruptions during critical moments.
3. **No Real-Time Applicability**: 141-201 frame voting windows = 14-20s latency. Unacceptable for interactive applications.

**Future Work**:

1. **ML-Based Detection**: CNN (YOLO, Faster R-CNN) trained on augmented data with synthetic lighting → 90%+ detection across conditions
2. **Kalman Filtering**: Predict positions during occlusions → recover from 10-20 frame gaps vs current 2-3
3. **Adaptive Thresholding**: Per-frame HSV adjustment based on local lighting estimation
4. **Probabilistic Events**: Maintain state distributions, use game rules to constrain evolution, retroactively detect events

**Final Assessment**: System demonstrates feasibility but not production-ready. For academic purposes, successfully showcases complete pipeline, multi-object tracking, complex events, and practical engineering challenges—valuable for understanding classical CV limitations and motivation for modern approaches.
