# KSMA Paper · 밀집 군중 CCTV 사람 검출

### YOLO26 기반 전이학습과 열화 증강을 활용한 밀집 군중 CCTV 사람 검출 성능 개선

**저화질·얼굴 비식별화·심한 가림이 겹친 공공 CCTV 환경에서, 소형 모델로 실시간 사람 검출 성능을 끌어올리는 연구.**

[English](README.en.md) · [연구 개요](paper/README.md) · [방법](docs/METHOD.md) · [평가 결과](docs/EVALUATION.md) · [전문](paper/FULL_PAPER.md)

`Python` · `YOLO26s` · `Ultralytics` · `PyTorch` · `OpenCV`

| MOT20 mAP50 | 복합 열화 mAP50 | 장당 인원 수 오차 | 처리 속도 |
|:---:|:---:|:---:|:---:|
| **0.607 → 0.902** | **0.485 → 0.883** | **113.2 → 30.9명** | **약 50 FPS** |

*COCO 사전학습 YOLO26s 대비 제안 모델의 결과입니다. MOT20 181장(장당 평균 141명), 입력 1280px, RTX 3090 기준. [평가 구성 및 비교 결과 →](docs/EVALUATION.md)*

## Overview

**공공 CCTV 영상은** 원거리 촬영으로 해상도가 낮고 압축 열화가 있으며, 개인정보 보호를 위해 얼굴이 모자이크로 비식별화되어 제공됩니다. 여기에 밀집 장면의 심한 가림까지 겹치면, 일반 사진(COCO)으로 사전학습된 범용 검출기의 성능은 크게 떨어집니다.

이 연구는 **공개 데이터만으로** 이 문제를 다룹니다. COCO 사전학습 YOLO26s를 군중 데이터셋 CrowdHuman으로 **전체 미세조정**하면서, 블러·JPEG 압축·저해상도와 **실제 머리 위치에 맞춘 얼굴 모자이크**를 학습 단계에서 적용해 CCTV의 화질 저하와 비식별화를 모사합니다.

## Key Contributions

| 핵심 설계 | 구현 방식 | 기술적 의미 |
|---|---|---|
| **군중 데이터 전체 미세조정** | 헤드를 사람 1클래스로 교체, 백본 포함 전 층을 CrowdHuman으로 재학습 | 사람 크기·가림·질감 등 저수준 특징까지 밀집 CCTV에 적응 |
| **머리 위치 기반 모자이크** | CrowdHuman 실제 머리 박스에 머리 크기 비례 블록(한 변 3~8블록)으로 픽셀화 | 실제 비식별화 패턴을 위치·크기까지 맞춰 모사 |
| **복합 열화 증강** | 모자이크·저해상도·블러·JPEG를 각 50% 확률로 독립 적용 | 단일 열화보다 모든 조건에서 균형 잡힌 강건성 확보 |
| **지름길 학습 검증** | 배경에만 모자이크 조각 8,734개를 삽입한 평가 세트 | "모자이크 = 사람"으로 학습하는 문제를 정량적으로 확인·억제 |

## Pipeline

![학습 및 평가 파이프라인](assets/pipeline.svg)

| 단계 | 처리 | 출력 |
|:---:|---|---|
| 1 | COCO 사전학습 YOLO26s의 검출 헤드를 사람 1클래스로 교체 | 초기 모델 |
| 2 | CrowdHuman 학습 세트에서 5,000장 무작위 추출 (장당 평균 약 23명) | 학습 데이터 |
| 3 | 머리 모자이크 → 저해상도 → 블러 → JPEG 순으로 각 50% 확률 오프라인 적용 | 열화 이미지 (원본 대체) |
| 4 | 전 층 미세조정: 입력 1280px, batch 16, 30 epoch, AdamW(lr 0.002) | 열화 없는 val 1,000장 mAP50 최고 모델 |
| 5 | MOT20 · AI Hub 비식별화 CCTV · CrowdHuman val(+배경 모자이크)에서 평가 | mAP50, 인원 수 오차, FPS |

[단계별 설계 →](docs/METHOD.md)

## Degradation Augmentation

![열화 증강 예시](assets/degradation_examples.png)

*(a) 원본, (b) 블러, (c) JPEG 압축, (d) 저해상도, (e) 사람 박스 상단 단순 모자이크, (f) 제안하는 머리 위치 모자이크*

사람 박스 상단에 모자이크를 단순히 덧씌우면 모델이 모자이크 무늬 자체를 사람의 단서로 학습합니다. 배경에 모자이크 조각만 넣은 세트에서 단순 증강 모델은 mAP50이 **0.212 하락**했지만, 제안 모델은 **0.005**만 하락했습니다.

## Evaluation

| Model | MOT20 | MOT20 복합 열화 | 인원 수 오차 | AI Hub 서면·동래 | AI Hub 자갈치 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s (COCO) | 0.607 | 0.485 | 113.2 | 0.804 | 0.865 | 53 |
| YOLO26x (COCO) | 0.687 | 0.531 | 99.1 | 0.823 | 0.888 | 24 |
| Transfer (증강 없음) | 0.894 | 0.801 | 34.3 | 0.791 | 0.789 | 62 |
| **Proposed** | **0.902** | **0.883** | **30.9** | 0.818 | 0.836 | 52 |

![MOT20 복합 열화 프레임 검출 예시](assets/mot20_detection_example.png)

*MOT20 복합 열화 프레임(정답 47명)에서 (a) 사전학습 YOLO26s와 (b) 제안 모델의 검출 결과.*

장당 1~6명의 저밀도 실제 CCTV(AI Hub)에서는 대형 YOLO26x가 가장 높았지만, 제안 모델은 2배 이상 빠르고 증강 없는 전이학습보다 높았습니다. 열화 종류별 분석과 지름길 학습 결과는 [EVALUATION.md](docs/EVALUATION.md)에 정리했습니다.

## Technology Stack

| 영역 | 기술 |
|---|---|
| 검출 모델 | YOLO26s (Ultralytics 8.4.174) |
| 학습 프레임워크 | PyTorch 2.11, AdamW |
| 열화 증강 | OpenCV 5.0 (모자이크·리사이즈·가우시안 블러·JPEG) |
| 데이터셋 | COCO(사전학습), CrowdHuman, MOT20, AI Hub 유동 인구 CCTV |
| 하드웨어 | NVIDIA RTX 3090 |

## Research

**국문 제목** · YOLO26 기반 전이학습과 열화 증강을 활용한 밀집 군중 CCTV 사람 검출 성능 개선  
**영문 설명** · Improving Person Detection in Dense-Crowd CCTV via YOLO26 Transfer Learning and Degradation Augmentation  
**저자** · 조승제, 김동규, 김병욱  
**소속** · 국립창원대학교 정보통신공학과

[연구 개요 →](paper/README.md) · [전문 →](paper/FULL_PAPER.md)

**Acknowledgment**

This research was supported by the ANCHOR program through the ANCHOR Center, Gyeongsangnam-do, funded by the Ministry of Education (MOE) and the Gyeongsangnam-do Provincial Government, Republic of Korea (2026-ANCHOR-16-002).

## Repository Guide

이 저장소는 연구 설계와 보고된 성능을 소개하는 **기술 포트폴리오**입니다. 공개 자료는 연구 설명과 도식으로 구성되어 있습니다.

```text
ksma-2026-crowd-cctv-detection/
├── README.md                 # 한국어 연구 소개
├── README.en.md              # English overview
├── assets/                   # 파이프라인 도식·열화 증강 예시·검출 예시
├── docs/
│   ├── METHOD.md             # 전이학습과 열화 증강 설계
│   └── EVALUATION.md         # 평가 조건과 비교 결과
└── paper/
    ├── README.md             # 연구 요약과 저자 정보
    └── FULL_PAPER.md         # 전문
```
