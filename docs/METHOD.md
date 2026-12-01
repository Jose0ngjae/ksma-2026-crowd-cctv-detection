# Method

## 1. Engineering Objective

목표는 **저화질·얼굴 비식별화·심한 가림**이 동시에 나타나는 공공 CCTV에서, 실시간으로 동작하는 소형 검출기로 사람을 정확히 찾는 것입니다. 실제 비식별화된 밀집 CCTV 학습 데이터는 구하기 어렵기 때문에, **공개 군중 데이터와 열화 증강만으로** 이 환경을 모사합니다.

![Pipeline](../assets/pipeline.svg)

## 2. Crowd-Data Transfer Learning

- **Base model:** COCO-pretrained YOLO26s.
- **Head:** 검출 헤드를 사람 1클래스로 교체.
- **Scope:** 백본을 포함한 **모든 층**을 재학습하는 전체 미세조정.
- **Rationale:** 밀집 저화질 CCTV는 사람 크기, 가림, 질감 등 저수준 특징이 COCO 사진과 크게 달라 특징 추출부까지 적응이 필요합니다.

| Parameter | Research configuration |
|---|---|
| Training data | CrowdHuman train에서 무작위 5,000장 (장당 평균 약 23명) |
| Input size | 긴 변 1280 px |
| Batch / Epochs | 16 / 30 |
| Optimizer | AdamW, learning rate 0.002 |
| Model selection | 열화 없는 CrowdHuman val 1,000장에서 mAP50 최고 epoch |
| Online augmentation | Ultralytics 기본 온라인 증강 (모든 모델 동일) |

## 3. Degradation Augmentation

OpenCV로 구현해 **학습 전에 오프라인**으로 적용합니다. 학습 이미지마다 아래 네 가지 열화를 이 순서로 **각각 50% 확률로 독립 적용**하며, 열화 이미지는 원본을 대체합니다.

| 순서 | Degradation | Setting |
|:---:|---|---|
| 1 | 얼굴 모자이크 | 실제 머리 박스에 사람마다 80% 확률, 머리 한 변 3~8블록 |
| 2 | 저해상도 | 0.3~0.6배 축소 후 원래 크기로 복원 |
| 3 | 가우시안 블러 | 커널 3 · 5 · 7 |
| 4 | JPEG 압축 | 품질 15~45 |

![Degradation examples](../assets/degradation_examples.png)

*(a) original, (b) blur, (c) JPEG compression, (d) low resolution, (e) naive mosaic on the top of the person box, (f) proposed head-position mosaic*

### Head-Position Mosaic

1. CrowdHuman의 **실제 머리 박스**를 모자이크 위치로 사용합니다.
2. 머리 한 변이 3~8개 블록이 되도록 **블록 크기를 머리 크기에 비례**해 정합니다.
3. 영역을 축소한 뒤 **최근접 이웃 보간**으로 확대해 픽셀화합니다.

### Baseline: Naive Box-Top Mosaic

비교를 위해 **사람 박스 상단 25% 영역에 고정 크기 블록**을 덧씌우는 단순 모자이크 증강 모델도 학습했습니다. 이 방식은 모자이크 위치와 크기가 실제 얼굴과 맞지 않아, 모델이 모자이크 무늬 자체를 사람의 단서로 학습하는 **지름길 학습(shortcut learning)** 이 발생할 수 있습니다.

## 4. Design Rationale

| Technical choice | Rationale |
|---|---|
| Full fine-tuning | 헤드만 교체하면 COCO의 저수준 특징이 남아 밀집·저화질 장면에 적응하지 못함 |
| Small model (YOLO26s) | 실시간 처리(약 50 FPS)를 유지하면서 대형 모델보다 높은 밀집 성능 확보 |
| Head-position mosaic | 실제 비식별화 패턴을 위치·크기까지 맞춰 지름길 학습을 억제 |
| Combined degradations | 단일 열화는 해당 조건에서만 효과가 있어, 네 가지를 함께 적용해 균형 확보 |
| Offline augmentation | 모든 모델에 같은 열화 데이터를 사용해 비교 조건을 통제 |
