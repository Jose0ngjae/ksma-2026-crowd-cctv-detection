# KSMA Paper · Dense-Crowd CCTV Person Detection

### Improving Person Detection in Dense-Crowd CCTV via YOLO26 Transfer Learning and Degradation Augmentation

**Real-time person detection with a small model in public CCTV, where low resolution, face de-identification, and heavy occlusion occur together.**

[한국어](README.md) · [Research summary](paper/README.md) · [Method](docs/METHOD.md) · [Evaluation](docs/EVALUATION.md) · [Full paper (Korean)](paper/FULL_PAPER.md)

`Python` · `YOLO26s` · `Ultralytics` · `PyTorch` · `OpenCV`

| MOT20 mAP50 | Combined-degradation mAP50 | Per-frame count error | Speed |
|:---:|:---:|:---:|:---:|
| **0.607 → 0.902** | **0.485 → 0.883** | **113.2 → 30.9** | **~50 FPS** |

*Proposed model vs. COCO-pretrained YOLO26s on 181 MOT20 frames (141 persons per frame on average), 1280 input, RTX 3090.*

## Overview

Public CCTV footage is low-resolution and compressed, faces are mosaicked for privacy, and dense scenes are heavily occluded. Detectors pretrained on everyday photos (COCO) degrade sharply under these conditions.

**The proposed approach** uses public data only. A COCO-pretrained YOLO26s is **fully fine-tuned** on CrowdHuman while blur, JPEG compression, low resolution, and a **face mosaic placed on the real head boxes** are applied during training to simulate CCTV degradation and de-identification.

## Engineering Contributions

- **Full fine-tuning on crowd data:** replace the head with a single person class and retrain every layer, including the backbone.
- **Head-position mosaic:** pixelate the real CrowdHuman head boxes with a block size proportional to head size (3–8 blocks per side).
- **Combined degradation:** apply mosaic, low-res, blur, and JPEG independently with probability 0.5 each.
- **Shortcut-learning check:** a background-mosaic set with 8,734 mosaic patches pasted only on the background.

## Pipeline

![Training and evaluation pipeline](assets/pipeline.svg)

| Step | Processing | Output |
|:---:|---|---|
| 1 | Replace the COCO-pretrained YOLO26s head with one person class | Initial model |
| 2 | Sample 5,000 CrowdHuman training images (~23 persons each) | Training data |
| 3 | Offline: head mosaic → low-res → blur → JPEG, each with p = 0.5 | Degraded images (replace originals) |
| 4 | Full fine-tuning: 1280 px, batch 16, 30 epochs, AdamW (lr 0.002) | Best model by val mAP50 |
| 5 | Evaluate on MOT20, AI Hub de-identified CCTV, CrowdHuman val (+background mosaic) | mAP50, count error, FPS |

![Degradation examples](assets/degradation_examples.png)

*(a) original, (b) blur, (c) JPEG, (d) low resolution, (e) naive box-top mosaic, (f) proposed head-position mosaic*

## Results

| Model | MOT20 | MOT20 comb. | Count err. | AI Hub A | AI Hub B | FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s (COCO) | 0.607 | 0.485 | 113.2 | 0.804 | 0.865 | 53 |
| YOLO26x (COCO) | 0.687 | 0.531 | 99.1 | 0.823 | 0.888 | 24 |
| Transfer (no aug.) | 0.894 | 0.801 | 34.3 | 0.791 | 0.789 | 62 |
| **Proposed** | **0.902** | **0.883** | **30.9** | 0.818 | 0.836 | 52 |

*AI Hub A: Seomyeon·Dongnae, B: Jagalchi (real de-identified CCTV, 1–6 persons per frame).*

A naive mosaic on the top of the person box caused shortcut learning (mAP50 −0.212 on the background-mosaic set), while the proposed model dropped only 0.005. See [EVALUATION.md](docs/EVALUATION.md) for the full ablation.

## Research

**Authors** · 조승제, 김동규, 김병욱  
**Affiliation** · Department of Information and Communication Engineering, Changwon National University

**Acknowledgment**

This research was supported by the ANCHOR program through the ANCHOR Center, Gyeongsangnam-do, funded by the Ministry of Education (MOE) and the Gyeongsangnam-do Provincial Government, Republic of Korea (2026-ANCHOR-16-002).
