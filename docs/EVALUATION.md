# Experimental Evaluation

## Setup

| Item | Configuration |
|---|---|
| Implementation | Ultralytics 8.4.174, PyTorch 2.11, OpenCV 5.0 |
| Hardware | NVIDIA RTX 3090 |
| Input size | 1280 px |
| Metric | mAP50 (IoU 0.5), 장당 인원 수 오차 (mean \|detections − persons\|), FPS |

## Evaluation Data

학습에 사용하지 않은 데이터로만 평가했습니다.

| Dataset | Size | 특징 | 용도 |
|---|---|---|---|
| MOT20 | 181장 | 4개 시퀀스에서 50프레임마다 추출, 장당 평균 141명 | 실제 밀집 감시 영상 |
| AI Hub 유동 인구 CCTV (A) | 1,410장 | 서면·동래 상권, 얼굴 실제 비식별화, 장당 1~6명 | 실제 비식별화 CCTV |
| AI Hub 유동 인구 CCTV (B) | 700장 | 자갈치시장, 얼굴 실제 비식별화, 장당 1~6명 | 실제 비식별화 CCTV |
| CrowdHuman val | 1,000장 | 열화 종류별 영향 분석 | 증강 종류별 비교 |
| 배경 모자이크 세트 | 1,000장 | CrowdHuman val 배경에만 머리 크기 모자이크 조각 8,734개 삽입 | 지름길 학습 검증 |

### Synthetic Degradation (Test)

모든 모델에 같은 고정 강도로 적용합니다. 블러·JPEG·저해상도는 **학습 범위를 벗어나는 강한 수준**입니다.

| Condition | Setting |
|---|---|
| Blur | 커널 15 |
| JPEG | 품질 10 |
| Low-res | 0.25배 |
| Mosaic | 8 px 블록 (MOT20은 박스 상단 중앙을 머리로 추정) |
| Combined | 모자이크 8 px + 저해상도 0.5배 + JPEG 품질 20 |

## Models

1. **YOLO26s / YOLO26x** — COCO 사전학습 모델 그대로 사용 (사람 클래스).
2. **Transfer** — CrowdHuman 전체 미세조정, 열화 증강 없음.
3. **Proposed** — CrowdHuman 전체 미세조정 + 네 가지 열화 증강.

## Main Results

| Model | MOT20 ↑ | MOT20 comb. ↑ | Count err. ↓ | AI Hub A ↑ | AI Hub B ↑ | FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s | 0.607 | 0.485 | 113.2 | 0.804 | 0.865 | 53 |
| YOLO26x | 0.687 | 0.531 | 99.1 | **0.823** | **0.888** | 24 |
| Transfer | 0.894 | 0.801 | 34.3 | 0.791 | 0.789 | **62** |
| **Proposed** | **0.902** | **0.883** | **30.9** | 0.818 | 0.836 | 52 |

**Reading the results**

- **밀집 장면:** COCO 사전학습 모델은 대형 YOLO26x도 0.687에 그쳤고, CrowdHuman 전이학습만으로 0.894까지 올라갔습니다.
- **열화 조건:** 복합 열화에서 열화 증강의 효과가 가장 컸습니다 (전이학습 0.801 → 제안 0.883).
- **실제 비식별화 CCTV:** 제안 모델은 증강 없는 전이학습보다 높았습니다. 다만 장당 1~6명의 저밀도 장면이라 대형 YOLO26x가 가장 높았습니다.
- **속도:** 제안 모델은 약 50 FPS로 YOLO26x(24 FPS)보다 2배 이상 빠릅니다.

![MOT20 detection example](../assets/mot20_detection_example.png)

*Detections on a MOT20 frame with combined degradation (47 persons): (a) pretrained YOLO26s, (b) proposed model.*

## Augmentation Ablation (CrowdHuman val)

| Training aug. | Orig. | Blur | JPEG | Low-res | Mosaic | Comb. | BG Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.896 | 0.715 | 0.760 | 0.765 | 0.714 | 0.700 | 0.002 |
| Blur | 0.891 | 0.827 | 0.710 | 0.825 | 0.695 | 0.672 | 0.002 |
| JPEG | 0.892 | 0.714 | 0.833 | 0.774 | 0.717 | 0.747 | 0.002 |
| Low-res | 0.894 | 0.824 | 0.752 | 0.845 | 0.711 | 0.700 | 0.002 |
| Mosaic-top | 0.883 | 0.706 | 0.136 | 0.756 | 0.334 | 0.520 | **−0.212** |
| Mosaic-head | 0.893 | 0.721 | 0.650 | 0.772 | 0.895 | 0.758 | −0.013 |
| **Proposed** | 0.885 | 0.833 | 0.825 | 0.846 | 0.866 | 0.844 | −0.005 |

*BG Δ: 배경 모자이크 세트에서의 mAP50 변화. Mosaic-top: 사람 박스 상단 단순 모자이크, Mosaic-head: 머리 위치 모자이크, Proposed: 네 가지 모두.*

- **단일 열화 증강**은 해당 조건에서만 향상되고, 네 가지를 함께 적용한 제안 모델은 원본 성능을 유지하며 모든 조건에서 균형 잡힌 성능을 보였습니다.
- **단순 박스 상단 모자이크**는 모자이크 조건 0.334, 강한 JPEG 0.136으로 오히려 성능이 떨어졌고, 배경 모자이크 세트에서 **0.212 하락**해 지름길 학습이 확인되었습니다.
- **머리 위치 모자이크**는 0.013, 제안 모델은 **0.005**만 하락했습니다. 실제 비식별화 CCTV(자갈치)에서도 단순 증강 0.613 대비 제안 모델 0.836이었습니다.
- 다만 머리 모자이크 **단독**은 강한 JPEG에서 0.650으로 증강 없는 모델(0.760)보다 낮아, 다른 열화와 병행해야 합니다.

## Research Takeaway

공개 데이터만으로도 **군중 데이터 전체 미세조정 + 머리 위치 기반 모자이크를 포함한 복합 열화 증강**을 적용하면, 비식별화된 밀집 CCTV에서 소형 모델로 실시간 사람 검출이 가능합니다. 모자이크는 실제 머리 위치와 크기에 맞춰 다른 열화와 함께 학습해야 지름길 학습을 피할 수 있습니다.

> **Limitation:** 밀집 영상(MOT20)의 모자이크는 합성이고 실제 비식별화 CCTV(AI Hub)는 저밀도 장면입니다. 실제 비식별화된 밀집 CCTV 데이터로 추가 검증이 필요합니다.
