# YOLO26 기반 전이학습과 열화 증강을 활용한 밀집 군중 CCTV 사람 검출 성능 개선

**조승제<sup>1</sup>, 김동규<sup>1</sup>, 김병욱<sup>1,*</sup>**
<sup>1</sup>국립창원대학교 정보통신공학과 · \*E-mail: bwkim@changwon.ac.kr

## 요약

저화질·비식별화된 밀집 CCTV 환경에서 사람 검출 성능을 개선하기 위해 COCO 사전학습 YOLO26s 모델을 CrowdHuman 데이터셋으로 전체 미세조정하고, 블러·JPEG 압축·저해상도·머리 위치 기반 모자이크 열화 증강을 적용하였다. 실험 결과, MOT20에서 mAP50이 0.607에서 0.902로, 복합 열화 환경에서는 0.485에서 0.883으로 향상되었으며, 약 50 FPS의 실시간 처리 속도를 유지하였다.

**Keywords:** Crowd Person Detection, Transfer Learning, YOLO26, De-identification, Degradation Augmentation

---

## Ⅰ. 서론

공공 CCTV 영상에서 밀집 인파의 수와 위치를 자동으로 파악하는 것은 안전 관리와 사고 예방에 중요하다. 그러나 공공 CCTV 영상은 원거리 촬영에 따른 저해상도와 압축 열화를 동반하고 개인정보 보호를 위해 얼굴이 모자이크로 비식별화되어 제공되며[1], 밀집 장면의 심한 가림까지 겹쳐 일반 사진 데이터셋 COCO[2]로 사전학습된 범용 검출기의 성능이 저하된다.

밀집 군중 검출에는 CrowdHuman[3] 같은 군중 데이터셋을 활용한 전이학습이 널리 쓰이고, 블러·압축·저해상도에는 열화 증강이 대표적이다[4]. 그러나 비식별화 모자이크를 열화로 다룬 검출 연구는 드물고, 사람 박스에 모자이크를 단순 적용하면 모델이 모자이크 무늬를 사람의 단서로 학습하는 지름길 학습[5]이 발생할 수 있다. 이에 본 연구에서는 COCO 사전학습 YOLO26s[6]를 CrowdHuman으로 전체 미세조정하고 블러·JPEG 압축·저해상도와 머리 위치 기반 모자이크를 결합한 열화 증강 기법을 제안한다. 모자이크를 실제 머리 위치와 크기에 맞춰 적용하고 배경 모자이크 평가로 지름길 학습 억제 효과를 검증하였다. 학습에 사용하지 않은 밀집 감시 영상 MOT20[7]에서 mAP50은 기존 0.607에서 0.902, 복합 열화 조건에서는 0.485에서 0.883으로 향상되었으며, 약 50 FPS로 동작하였다.

## Ⅱ. 실험방법

### 2.1 군중 데이터 전이학습

제안 기법은 COCO로 사전학습된 YOLO26s의 검출 헤드를 사람 1클래스로 교체한 뒤 백본을 포함한 모든 층을 CrowdHuman으로 재학습하는 전체 미세조정 방식이다. 밀집 저화질 CCTV는 사람 크기, 가림, 질감 등 저수준 특징이 COCO 사진과 크게 달라 특징 추출부까지 적응이 필요하기 때문이다. 학습 데이터는 CrowdHuman 학습 세트에서 무작위로 추출한 5,000장(장당 평균 약 23명)이며, 입력 긴 변 1280픽셀, 배치 16, 30 epoch, AdamW(학습률 0.002)로 학습하고 열화 없는 CrowdHuman 검증 세트 1,000장에서 mAP50이 가장 높은 epoch의 모델을 선택하였다.

### 2.2 머리 위치 기반 모자이크를 포함한 열화 증강

열화 증강은 OpenCV로 구현하여 학습 전에 오프라인으로 수행하였으며, 학습 이미지마다 얼굴 모자이크, 저해상도(0.3~0.6배 축소 후 복원), 가우시안 블러(커널 3·5·7), JPEG 압축(품질 15~45)을 이 순서로 각각 50% 확률로 독립 적용하였다. Fig. 1은 이러한 열화 증강을 적용한 이미지의 예시를 보여준다. 얼굴 모자이크는 CrowdHuman의 실제 머리 박스에 사람마다 80% 확률로 적용하며, 머리 한 변이 3~8개 블록이 되도록 블록 크기를 머리 크기에 비례해 정한 뒤 영역을 축소하고 최근접 이웃 보간으로 확대하여 픽셀화하였다. 비교를 위해 사람 박스 상단 25% 영역에 고정 크기 블록을 덧씌우는 단순 모자이크 증강 모델도 학습하였다. 열화 이미지는 원본을 대체하며, Ultralytics의 기본 온라인 증강은 모든 모델에 동일하게 적용하였다.

![Fig. 1](../assets/degradation_examples.png)

*Fig. 1. Examples of degradation augmentation used for training: (a) original, (b) blur, (c) JPEG compression, (d) low resolution, (e) naive mosaic on the top of the person box, (f) proposed head-position mosaic*

## Ⅲ. 시스템 구현 및 성능 평가

### 3.1 구현 및 실험 구성

제안 기법은 Ultralytics 8.4.174, PyTorch 2.11, OpenCV 5.0으로 구현하였고 RTX 3090 GPU에서 학습·평가하였다. 평가 데이터는 학습에 사용하지 않은 실제 밀집 감시 영상 MOT20 181장(4개 시퀀스에서 50프레임마다 추출, 장당 평균 141명), 얼굴이 실제로 비식별화된 국내 공공 CCTV인 AI Hub 유동 인구 데이터[1]의 서면·동래 상권 1,410장과 자갈치시장 700장(장당 1~6명), 열화별 영향과 지름길 학습 분석을 위한 CrowdHuman 검증 세트 1,000장이다. 합성 열화는 모든 모델에 같은 고정 강도로 가하였으며, 블러(커널 15)·JPEG 압축(품질 10)·저해상도(0.25배)는 학습 범위를 벗어나는 강한 수준, 모자이크는 8픽셀 블록(MOT20은 박스 상단 중앙을 머리로 추정), 복합 조건은 모자이크 8픽셀·저해상도 0.5배·JPEG 품질 20이다. 지름길 학습 검증에는 CrowdHuman 검증 세트의 배경에만 머리 크기의 모자이크 조각 8,734개를 삽입한 배경 모자이크 세트를 사용하였다.

### 3.2 성능 평가

MOT20에서 COCO 사전학습 YOLO26s는 mAP50 0.607, 장당 인원 수 오차 113.2명으로 밀집 장면에서 낮은 성능을 보였으며, 대형 YOLO26x도 0.687에 그쳤다. CrowdHuman 전이학습으로 mAP50은 0.894로 향상되었고, 열화 증강을 추가한 제안 모델은 0.902, 인원 수 오차 30.9명을 기록하였다. Table 1은 모델별 주요 성능 비교 결과이다. 모자이크·저해상도·압축 복합 조건에서는 사전학습 0.485, 전이학습 0.801, 제안 모델 0.883으로 열화 증강 효과가 가장 컸으며, Fig. 2는 정답 47명 중 사전학습 모델이 27명, 제안 모델이 42명을 검출한 예이다. 실제 비식별화 CCTV에서 제안 모델은 서면·동래 0.818, 자갈치 0.836으로 증강 없는 전이학습보다 높았으나, 장당 1~6명의 저밀도 장면에서는 사전학습 YOLO26x(0.823, 0.888)가 가장 높았다. 제안 모델은 약 50 FPS로 YOLO26x(24 FPS)보다 2배 이상 빨랐다.

*Table 1. mAP50 (IoU 0.5), per-frame count error (mean \|detections − persons\|), and FPS at 1280 input (YOLO26s/x: COCO-pretrained; Transfer: fine-tuned on CrowdHuman without augmentation; AI Hub A: Seomyeon·Dongnae, B: Jagalchi)*

| Model | MOT20 | MOT20 comb. | Count err. | AI Hub A | AI Hub B | FPS |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26s | 0.607 | 0.485 | 113.2 | 0.804 | 0.865 | 53 |
| YOLO26x | 0.687 | 0.531 | 99.1 | 0.823 | 0.888 | 24 |
| Transfer | 0.894 | 0.801 | 34.3 | 0.791 | 0.789 | 62 |
| **Proposed** | **0.902** | **0.883** | **30.9** | 0.818 | 0.836 | 52 |

![Fig. 2](../assets/mot20_detection_example.png)

*Fig. 2. Detections on a MOT20 frame with combined degradation (47 persons): (a) pretrained YOLO26s detects 27, (b) the proposed model detects 38*

CrowdHuman 검증 세트에서 단일 열화 증강은 해당 조건에서만 성능이 향상되었으나, 네 가지 열화를 적용한 제안 모델은 원본 성능을 유지하며 모든 조건에서 균형 잡힌 성능을 보였다. Table 2는 열화 증강 종류별 성능 비교 결과이다. 사람 박스 상단에 모자이크를 적용한 단순 증강은 모자이크 조건 0.334, 강한 JPEG 압축 0.136으로 성능이 저하되었으며, 배경 모자이크 세트에서 mAP50이 0.212 하락해 지름길 학습이 확인되었다. 반면 머리 위치 기반 증강은 0.013, 제안 모델은 0.005만 하락했으며, 자갈치에서도 단순 증강 0.613 대비 제안 모델 0.836으로 유효성을 확인하였다. 다만 머리 모자이크 단독 증강은 강한 JPEG 압축에서 0.650으로 증강 없는 모델(0.760)보다 낮아, 다른 열화와 병행할 필요가 있다.

*Table 2. mAP50 on the CrowdHuman validation set by training augmentation (top/head: box-top and head-position mosaic; Proposed: all four; BG Δ: change on the background-mosaic set)*

| Training aug. | Orig. | Blur | JPEG | Low-res | Mosaic | Comb. | BG Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.896 | 0.715 | 0.760 | 0.765 | 0.714 | 0.700 | 0.002 |
| Blur | 0.891 | 0.827 | 0.710 | 0.825 | 0.695 | 0.672 | 0.002 |
| JPEG | 0.892 | 0.714 | 0.833 | 0.774 | 0.717 | 0.747 | 0.002 |
| Low-res | 0.894 | 0.824 | 0.752 | 0.845 | 0.711 | 0.700 | 0.002 |
| Mosaic-top | 0.883 | 0.706 | 0.136 | 0.756 | 0.334 | 0.520 | -0.212 |
| Mosaic-head | 0.893 | 0.721 | 0.650 | 0.772 | 0.895 | 0.758 | -0.013 |
| **Proposed** | 0.885 | 0.833 | 0.825 | 0.846 | 0.866 | 0.844 | -0.005 |

## Ⅳ. 결론

본 연구에서는 저화질·비식별화된 밀집 군중 CCTV에서의 사람 검출을 위해 COCO 사전학습 YOLO26s를 CrowdHuman으로 전체 미세조정하면서 머리 위치 기반 모자이크를 포함한 열화 증강을 결합하는 학습 기법을 제안하였다. 제안 모델은 MOT20에서 mAP50 0.902, 복합 열화 조건 0.883으로 사전학습 모델(0.607, 0.485)을 크게 앞섰고, 장당 인원 수 오차를 113명에서 31명으로 줄이면서 약 50 FPS로 동작하였다. 또한 모자이크를 머리 위치에 크기를 맞춰 다른 열화와 함께 학습해야 지름길 학습을 피할 수 있음을 확인하였다. 다만 밀집 영상의 모자이크는 합성이고 실제 비식별화 CCTV는 저밀도 장면이어서, 향후 실제 비식별화된 밀집 CCTV 데이터로 추가 검증이 필요하다.

## 감사의 글

본 과제(결과물)는 교육부와 경상남도의 재원으로 지원을 받아 수행된 「지역성장인재양성체계(앵커)」의 연구결과입니다.(2026-ANCHOR-16-002)

## References

1. National Information Society Agency (NIA), CCTV Video Data for Floating Population Analysis, AI Hub [Internet]. Available: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=489.
2. T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," in Proc. European Conference on Computer Vision (ECCV), Zurich, Switzerland, pp. 740-755, Sep. 2014. doi: 10.1007/978-3-319-10602-1_48.
3. S. Shao et al., "CrowdHuman: A Benchmark for Detecting Human in a Crowd," arXiv preprint arXiv:1805.00123, Apr. 2018.
4. D. Hendrycks and T. Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations," in Proc. International Conference on Learning Representations (ICLR), New Orleans, LA, USA, May 2019.
5. R. Geirhos et al., "Shortcut Learning in Deep Neural Networks," Nature Machine Intelligence, Vol. 2, No. 11, pp. 665-673, Nov. 2020. doi: 10.1038/s42256-020-00257-z.
6. Ultralytics, YOLO26 Documentation [Internet]. Available: https://docs.ultralytics.com/models/yolo26/.
7. P. Dendorfer et al., "MOT20: A Benchmark for Multi Object Tracking in Crowded Scenes," arXiv preprint arXiv:2003.09003, Mar. 2020.
