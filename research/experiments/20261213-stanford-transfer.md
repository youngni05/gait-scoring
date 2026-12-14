# D+E 사전학습과 Stanford 미세조정 방법별 좌우 GDI 비교

Stanford 개발 자료의 사람별 5분할에서 BA-STGCN 기반 모델과 MotionAGFormer 기반 모델을 비교한다. A는 Stanford 단독 학습, B는 Maastricht·Pisa 실측과 Antwerp 분할별 D+E 합성 60% 사전학습 후 전체 미세조정, C는 같은 사전학습 후 GDI 출력부만 미세조정, D는 관절점 검출 오차를 모사한 사전학습 후 전체 미세조정이다. 같은 기록의 기존 Stanford 모델과 좌우 평균 점수 및 개별 점수의 MAE를 비교한다.

2026-12-14 · 로컬 평가·검산 완료.
