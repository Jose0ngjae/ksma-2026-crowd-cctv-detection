# Research Manuscript

**국문 제목:** YOLO26 기반 전이학습과 열화 증강을 활용한 밀집 군중 CCTV 사람 검출 성능 개선  
**영문 설명:** Improving Person Detection in Dense-Crowd CCTV via YOLO26 Transfer Learning and Degradation Augmentation  
**저자(원고):** 조승제, 김동규, 김병욱 · 국립창원대학교 정보통신공학과

## Summary

저화질·비식별화된 밀집 CCTV 환경에서 사람 검출 성능을 개선하기 위해 COCO 사전학습 YOLO26s 모델을 CrowdHuman 데이터셋으로 전체 미세조정하고, 블러·JPEG 압축·저해상도·머리 위치 기반 모자이크 열화 증강을 적용하였다. 실험 결과, MOT20에서 mAP50이 0.607에서 0.902로, 복합 열화 환경에서는 0.485에서 0.883으로 향상되었으며, 약 50 FPS의 실시간 처리 속도를 유지하였다.

**Keywords:** Crowd Person Detection, Transfer Learning, YOLO26, De-identification, Degradation Augmentation

## Research Materials

- [Full paper (전문)](FULL_PAPER.md)
- [Project overview](../README.md)
- [Method](../docs/METHOD.md)
- [Evaluation](../docs/EVALUATION.md)
