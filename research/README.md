# 보행패턴 점수와 촬영 조건별 검증

해피워크는 한 방향에서 찍은 보행 영상으로 좌우 보행편차지수(GDI)를 추정한다. 점수를 해석하려면 검사실 측정값에 얼마나 가까운지, 같은 걸음이 촬영 방향에 따라 얼마나 다르게 보이는지 함께 확인해야 한다.

[앱과 실행 방법](../README.md) · [GDI 기준집단과 평가 분할](gdi-standards.md) · [연구 과정](gdi-research-decisions.md) · [실험 등록부](experiments/README.md) · [용어](glossary.md)

## Stanford 평가 결과

| 모델 | 개발 692명 다리별 MAE | 별도 222명 다리별 MAE | 별도 222명 개인 순위상관 |
|---|---:|---:|---:|
| 기존 CNN·STT 결합 | **6.516** | **6.249** | **.835** |
| 앱 모델 A+B | 6.809 | 6.636 | .816 |
| 연구 후보 A+B + 선택 F | 6.913 | 6.713 | .813 |

기존 논문·발표의 **6.52점**은 개발 집단에서 본인을 학습에서 제외한 5분할 예측을 합친 값이다. 별도 평가 222명은 개발 명단과 겹치지 않는다. 다리별 MAE는 작을수록, 양쪽을 평균한 개인 점수의 순위상관은 1에 가까울수록 좋다.

## 촬영 방향에 따른 오차와 점수 차이

기존 화면의 전체 점수는 CNN·STT 결합이 가장 정확했다. 반면 같은 걸음을 측면과 전후면으로 나눠 비교한 Stanford 187명에서 두 화면의 점수 차이는 기존 결합 7.06점, A+B 6.72점, 선택 F 5.04점이었다. 이 187명은 별도 평가 222명의 일부다.

**선택 F**는 한 화면의 구간 중 75% 이상에서 전후면 조건을 확인했을 때만 F를 쓴다. Stanford 전후면의 개인 평균 오차가 A+B 8.30점에서 6.97점으로 줄었다. MoVi 37명의 전후면에서는 개인 순위상관이 .199로 낮았다. [실제 두 화면과 3D 투영 결과](experiments/20261222-view-selection.md) · [조건별 수치 CSV](experiments/20261222-view-selection/metrics.csv)

## 앱의 점수 산출 방식

<p align="center">
  <img src="assets/happywalk-result-example.png" width="330" alt="해피워크 발표용 결과 화면. 왼쪽 GDI 71.0점, 오른쪽 75.8점과 분당 걸음 수, 좌우 걸음 시간, 무릎 움직임 폭이 표시된다.">
</p>

휴대폰에서 얻은 관절점으로 124프레임 구간을 고르고 A+B가 다리별 15개 특징을 추정한다. 각 구간에서 계산한 좌우 GDI를 영상별로 평균한다. [앱의 구간 선택과 설치 조건](../ai-module/README.md) · [고정 카메라 통과와 이웃한 구간의 학습](experiments/20261220-abq5.md)

## 연구 주제별 안내

| 주제 | 주요 자료 |
|---|---|
| [1. 평가 지표 선정](questions/01-assessment.md) | 일상 보행의 장점과 직선 보행에서 놓치는 기능 |
| [2. 관절점 기반 GDI 추정](questions/02-gdi-estimation.md) | [4초 CNN 비교](experiments/20261219-single-camera-gdi.md) · [직접 예측과 15개 특징 복원](experiments/20261220-gdi-feature-comparison.md) |
| [3. 촬영 환경과 구간 선택](questions/03-home-measurement.md) | [짧은 왕복과 점수 보류](experiments/20261204-segment-hold.md) · [방향·높이·다구간 평균](experiments/20261220-gdi-view-and-window.md) · [팀 고정 촬영](experiments/20261220-real-fixed-pq.md) |
| [4. 정확도와 반복 측정](questions/04-validation.md) | [기존 결합 모델](selected/README.md) · [MoVi 29명 동시 촬영](experiments/20261220-sync-rgb.md) · [다방향 후속 평가](experiments/20261222-view-selection.md) |
| [5. GDI 보완 지표](questions/05-complementary-measures.md) | [POMA 산출자 비교](experiments/20261220-poma-ab.md) · [보행속도와 15개 특징의 추가 효과](experiments/20261220-function-features.md) |

## 연구 기록과 모델

[주요 선행연구](literature/README.md) · [논문 관련 실험](paper-related/README.md) · [이전 실험 보관소](archive/README.md) · [2026년 11월 모델 배포본](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106) · [출처와 이용 조건](licenses/README.md)

11월 배포본에는 현재 앱의 A+B 가중치와 후속 후보 F가 포함되지 않는다.
