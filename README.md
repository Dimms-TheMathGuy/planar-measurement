i# planar-measure

**Lightweight Perception and Decision-Making for Metric Measurement of Planar Surfaces from Smartphone Photos**

Scope 1 for Plane-Aware Three-View SFM Research later. This project explore around planar and homography.

> Status: work in progress. No results yet.

## What is this?

A system that estimates real-world dimensions (cm) of planar surfaces (walls, boards, posters, facades) from 2-3 smartphone photos. Besides the measurement, it outputs a **decision** on whether the result can be trusted: `Reliable` / `Uncertain` / `Retake`.

Example use cases: quick room/wall size estimates for property listings or renovation quotes, without a measuring tool.

## Research questions

1. How accurate (cm, %) is homography-based measurement with lightweight vs heavy feature extractors, as a function of distance and viewing angle?
2. Does image enhancement improve or hurt that accuracy, and does the effect differ per detector?
3. How well do match statistics predict whether a measurement is reliable (decision layer)?

## Pipeline

1. **Input:** 2-3 photos of a planar surface + a scale reference (ArUco / checkerboard)
2. **Enhancement:** CLAHE, gamma, denoise (evaluated, not just applied)
3. **Feature extraction:** lightweight (ORB / XFeat) vs heavy (SIFT / SuperPoint + LightGlue)
4. **Matching + geometric verification:** ratio test, RANSAC, normalized DLT homography
5. **Three-view consistency:** `H13 ≈ H23 · H12` as an extra reliability signal
6. **Decision layer:** lightweight model on match statistics (inlier ratio, spatial coverage, DLT conditioning, three-view residual) -> Reliable / Uncertain / Retake
7. **Interactive demo:** upload photos, view keypoints and matches, click two points to measure, see the decision

## Dataset

Primary: self-captured photos with physical ground truth.
- Printed and real planar targets with scale markers; true size measured once per target
- Variation in distance, viewing angle, and lighting
- Devices: iPhone 16, Xiaomi 14T, Realme 5 Pro
- Collected through a mobile form-style app (photo + label + metadata in one go), pulled later via API

Secondary (validation only, no cm ground truth):
- [HPatches](https://github.com/hpatches/hpatches-dataset) for homography error in pixels
- MIDV-500 / MIDV-2019 for scale checks on known-size objects

## Planned structure

```
data/          # raw and processed photos, metadata
src/           # pipeline: enhancement, features, homography, decision
experiments/   # ablations and analysis notebooks/scripts
app/           # interactive demo
docs/          # proposal, report, notes
```

## Deployment plan

- Serve the model from a low-budget VPS
- Android app on top of it (later)

## Team

- Mohammad Dimas Afradika
- Maulana Isabril Hafidz
- Rayyan
