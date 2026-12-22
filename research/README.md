# 해피워크 보행 연구

해피워크는 걸을 때 골반과 다리가 움직이는 모습을 바탕으로 왼쪽과 오른쪽의 **보행패턴 점수**를 추정합니다. 이 점수의 기준으로 쓰는 보행편차지수(GDI)는 관절의 움직임이 기준 보행에서 얼마나 벗어나는지 나타냅니다.

[앱 소개](../README.md) · [연구 과정](gdi-research-decisions.md) · [실험 등록부](experiments/README.md) · [용어](glossary.md)

## 검사실 측정값과의 차이

영상에서 추정한 점수와 같은 방문에 검사실에서 측정한 점수를 다리별로 비교했습니다. 모델을 개발할 때 학습에서 제외해 둔 사람들의 기록을 사용했습니다.

| 분석 방법 | 검사실 점수와의 평균 절대오차 |
|---|---:|
| 기존 연구 모델 | 6.25점 |
| 현재 앱의 다방향 모델 | 6.64점 |

이 비교에서는 기존 연구 모델의 오차가 더 작았습니다. 앱에서 여러 방향의 걸음을 학습한 이유는 카메라를 놓을 자리가 좁거나 사람이 카메라 쪽으로 걸어오는 상황에서도 점수를 얻기 위해서입니다.

[발표의 6.52점과 위 표의 6.25점이 나온 과정](gdi-standards.md) · [모델 개발 과정](gdi-research-decisions.md)

## 촬영 방향에 따른 점수 차이

걸어갈 때와 돌아올 때는 같은 사람도 보폭이나 속도가 달라질 수 있습니다. 그래서 같은 걸음을 옆과 앞 또는 뒤에서 동시에 촬영한 기록을 찾아 각 화면을 따로 분석했습니다.

Stanford 자료에서 두 화면의 점수는 현재 앱 모델로 평균 **6.72점** 차이가 났습니다. 후속 연구에서는 정면이나 후면이 뚜렷할 때 그 방향에 맞춰 추가 학습한 모델을 사용했습니다. 두 화면의 차이는 **5.04점**으로 줄었습니다.

다만 두 화면에서 비슷한 점수를 받아도 검사실 점수와는 차이가 날 수 있습니다. 실제로 전체 평가 기록에서 후속 모델의 오차는 현재 앱보다 조금 커졌습니다. 이 방법은 연구 후보로 남겨 두었습니다.

[촬영 방향별 연구 결과](experiments/20261222-view-selection.md) · [조건별 수치 CSV](experiments/20261222-view-selection/metrics.csv)

## 앱의 점수 산출 방식

<p align="center">
  <img src="assets/happywalk-result-example.png" width="330" alt="해피워크 발표용 결과 화면. 왼쪽 GDI 71.0점, 오른쪽 75.8점과 분당 걸음 수, 좌우 걸음 시간, 무릎 움직임 폭이 표시됩니다.">
</p>

영상에서 걸음이 이어지는 부분을 약 4초씩 나눕니다. 각 구간에서 다리마다 관절 움직임의 특징 15개를 추정해 점수로 바꾼 뒤, 왼쪽과 오른쪽을 따로 평균합니다.

[분석 구간 선택 기준](../ai-module/README.md#앱의-gdi-분석) · [고정 카메라 앞을 지나는 보행의 학습](experiments/20261220-abq5.md)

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

11월 배포본은 이전 연구 모델입니다. 현재 앱의 모델 파일은 [설치 안내](../ai-module/README.md)에 따라 별도로 준비해 주세요.
