# 초기 1D-CNN 기준 실험

2026-10-30 실험 · 초기 695명 비교 · [후속 다구간 개발 692명과 별도 평가 222명의 구분](../gdi-standards.md)

관절 좌표를 작은 1D-CNN에 직접 넣으면 고정 MotionBERT가 뽑은 특징을 Ridge 회귀에 쓰는 방법보다 보행편차지수(GDI)를 더 정확히 예측할 수 있을까?

## 결과와 한계

같은 695명·1,064기록을 5묶음으로 나눠 비교했다. 각 사람은 자신의 기록을 학습에 쓰지 않은 모델로 평가했다. 표의 MAE(평균 절대오차)는 예측값과 실제 점수 차이의 절댓값을 사람마다 같은 비중으로 평균한 값이다.

| 방법 | 사람별 MAE (점) |
|---|---:|
| 고정 MotionBERT+Ridge | 8.526630 |
| MotionBERT 마지막 단계 부분학습 | 8.354702 |
| 초기 CNN | 8.683496 |

**초기 CNN은 5개 평가 분할 모두에서 Ridge보다 오차가 컸다.** 사람을 다시 뽑아 계산한 오차 증가량의 95% 구간은 -0.148~0.476점으로 0을 포함했다. 이번 비교에서는 CNN으로 바꿨을 때 오차가 줄어든다는 근거를 얻지 못했다. 독립 최종 자료에서의 성능과 임상 활용 가능성은 별도로 검증해야 한다.

높은 점수를 낮게 예측하는 경향과 학습·평가 오차 차이가 남았다. 학습시간만으로 그 차이를 설명할 근거는 부족하다. [전체·집단별 수치](results/metrics.csv), [분할별 수치](results/fold_metrics.csv), [학습 곡선](results/learning_curves.csv), [점수대별 수치](results/score_bands.csv), [상세 집계](results/summary.json)

## 입력부터 평가까지

전처리된 관절 좌표 `[기록 수,124,17,3]` → 51개 시계열로 재배치 → 1D 합성곱 6층 → 작은 출력층 → 좌우 GDI 두 값으로 처리한다. 마지막 축은 x·y·관측 신뢰도다. 창별 좌표 정규화·클리핑을 유지했고 새 결측 보간·평활화는 추가하지 않았다. 관절 순서와 입력 범위는 [input_contract.json](input_contract.json)에 있다.

1. 매번 평가할 139명을 남겨 두고 나머지 556명에서 내부 학습 417명과 검증 139명을 네 번 바꿔 학습했다.
1. 내부 검증 오차로 학습 횟수(epoch)를 골랐다. 556명으로 새로 학습한 뒤 남겨 둔 139명을 평가했다. 선택한 epoch는 97·66·93·89·71이었다.
1. 5개 평가 분할에서 내부 학습 20개와 재학습 5개, 총 25개 학습·52,125회 갱신을 마쳤다.

57,824개 파라미터, 채널 32·커널 8의 합성곱 6층, Pool 2·2·3, Dropout 0.5, Dense 10→2 구조다. RMSprop 시작 학습률 0.001, 배치 32, 최대 100epoch를 사용했다. 정답의 최솟값·범위는 해당 학습 집단의 기록으로만 구했다. 전체 설정은 [protocol.json](protocol.json)에 있다.

[Stanford 공개 CNN](https://github.com/stanfordnmbl/mobile-gaitlab/tree/4167ee6213ac81fb9168f4e20c6538d42a41a5a6/training)의 구조를 참고해 PyTorch로 구현했다. 이 실험에서는 17관절을 한 구간에서 읽고 좌우 점수를 함께 예측했다. 원 구현은 한쪽 다리의 12특징을 쓰고 여러 구간의 결과를 평균하므로 원 논문의 성능을 재현하려면 이 조건을 먼저 맞춰야 한다. [출처와 지문](sources/provenance.json), [원 코드 라이선스](sources/LICENSE)

## 자료와 검산

기존 검산에서는 25개 학습의 분할·예측·곡선 지문과 내부 epoch 선택을 확인하고 결과를 다시 집계했다. [당시 검산](results/verification.json)의 `checkpoints_downloaded=false`는 당시 상태다. 배포용 가중치 회수와 예측 확인은 [공개 검증 기록](../publication-verification.json)에 따로 남겼다.

## 배포 목적과 이용 조건

**배포 목적은 대학 과목 제출용 비상업적 연구 결과 공유다.** 모델 압축의 `RESEARCH_USE.md`, `SOURCES.md`, `MODIFICATIONS.md`, `NOTICE.md`, `LICENSES/`에 출처와 조건을 동봉했다. [CNN 묶음의 출처·라이선스](../licenses/bundles/cnn/SOURCES.md), [수정 내역](../licenses/bundles/cnn/MODIFICATIONS.md)

## 가중치로 예측하기

[cnn-initial695-weights.tar.gz](https://github.com/youngni05/gait-scoring/releases/download/research-initial-models-20261101/cnn-initial695-weights.tar.gz)를 받아 압축을 푼다. 다음 명령은 저장소 최상위에서 실행한다. 입력은 원 실험과 같은 전처리를 마친 float32 NumPy `.npy` 배열이다.

```bash
python -m pip install -r research/2026-10-30-cnn-baseline695/requirements.txt
python research/2026-10-30-cnn-baseline695/predict.py --weights /path/to/cnn/fold0.pt --input /path/to/prepared_windows.npy --output /path/to/gdi_predictions.npy
```

출력은 `[기록 수,2]`, 순서는 왼쪽·오른쪽이다. 0~100으로 자르지 않는다. 연구의 평가값을 재현할 때는 각 사람의 기록을 학습에 쓰지 않은 해당 분할 모델을 사용해야 한다. 이 명령은 원본 영상의 관절 추출·전처리까지 수행하지 않는다.
