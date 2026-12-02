# 실제 SPPB 총점 예측 — 44명 보행 마커 실험

**현재 상태: 후속 실험 중단. 프로젝트가 GDI 예측을 중심으로 전환해 이 연구는 과거 기록으로 보존한다(2026-11-02).** 아래 실험은 2026-10-30 실행·검산을 완료했다.

## 결과

**44명 각각의 3초 보행 기록 5개를 RF(랜덤 포레스트)로 예측해 평균했을 때, 실제 SPPB 총점과의 평균 절대 오차(MAE)는 1.001점이었다.** 한 사람당 총 15초 분량을 사용한 결과다. 220개 보행 기록을 사용했지만, 오차는 실제 총점이 있는 44명을 기준으로 계산했다.

| 방법 | 사람별 MAE(점)↓ |
|---|---:|
| 평균 기준선 | 1.380 |
| 중앙값 기준선 | 1.318 |
| Ridge | 1.142 |
| RF | 1.001 |
| CNN | 1.236 |
| TCN | 1.194 |

평균·중앙값 기준선은 해당 분할의 학습 참가자 총점에서 평균이나 중앙값을 구해 평가 참가자 모두에게 적용한다. RF의 MAE에서 중앙값 기준선의 MAE를 빼면 -0.318점이었다. 저장 예측에서 사람 단위로 다시 뽑아 얻은 95% 구간은 -0.634~-0.021점이다. 이 구간은 새 자료에서 다시 학습하거나 모델을 선택할 때 생기는 변동까지 포함하지 않는다. [방법별 집계](results/summary.json)

보행 1·3·5회 예측을 평균하는 사후 비교에서 RF MAE는 각각 1.075·1.024·1.001점이었다. 이 비교로 새 모델을 선택하지 않았다. [사후 비교 조건](results/aggregation-protocol.json), [보행 횟수별 결과](results/aggregation-sensitivity.csv)

실제 총점은 5~12점이었고 5점과 6점은 각각 1명뿐이었다. 전체 평균만으로 낮은 점수대의 성능을 판단하기 어렵다. 0~4점은 자료에 없어 성능을 확인할 수 없었다. [실제 총점별 오차](results/errors-by-actual-score.csv)

## 입력과 비교 방법

44명의 Vicon 보행 마커와 같은 사람의 평가표에 제공된 실제 SPPB 총점을 연결했다. 별도 MAT 자료의 등급을 합산한 과거 실험은 등급의 점수 정의를 확인할 수 없어 이 실험과 구분한다.

1. 원래 100Hz 자료에서 연속 3초를 골라 30Hz·91시점으로 맞췄다. 12개 3D 마커의 골반 기준 좌표 36개와 골반 속도 3개로 총 39채널을 만들었다. 마커 위치는 선택 구간의 골반 중심·다리 길이·이동 방향을 기준으로 정리했다. 결측을 채우거나 짧은 기록을 늘리지 않았다.
2. 사람 단위로 5분할해 평가했다. 같은 사람의 5개 기록은 한 분할에 뒀다. 학습 집단 안의 사람 3분할로 설정과 학습 종료 시점을 정했고, 정규화와 정답 변환도 해당 학습 집단의 기록으로 계산했다.
3. Ridge·RF에는 채널별 평균·표준편차·평균 절대 시간 변화량을, CNN·TCN에는 시간순 시계열을 넣었다. 나이·성별·다른 임상검사는 입력에서 제외했다. 각 사람의 5회 예측을 평균해 실제 총점과 비교했다.

[입력과 모델 설정](protocol.json)

## 모델로 실행하기

**대학 과목 제출용 비상업적 연구 결과로 배포한다.** 모델 압축에 출처·CC BY 4.0 원문·수정 내역을 동봉했다. [출처](../../licenses/bundles/sppb/SOURCES.md), [수정 내역](../../licenses/bundles/sppb/MODIFICATIONS.md), [적용 범위](../../licenses/README.md)를 함께 확인한다.

[SPPB 모델 묶음](https://github.com/youngni05/gait-scoring/releases/download/research-functional-archive-20261102/sppb-archived-models-20261102.tar.gz)을 받아 푼다. 입력은 원 실험과 같은 전처리를 마친 float32 `[기록 수,39,91]` NumPy 배열이다. [설정](protocol.json)의 마커 순서대로 각 마커의 옆·진행·수직 방향 좌표를 연결하고, 마지막에 같은 세 방향의 골반 속도를 넣는다. 원래 카메라 축의 x/y/z는 실험에서 정한 방향으로 먼저 변환해야 한다.

Python 3.12 환경에서 저장소 최상위로 이동해 실행한다.

```bash
python -m pip install -r research/archived-sppb-tug/2026-10-30-sppb-older44/requirements.txt
python research/archived-sppb-tug/2026-10-30-sppb-older44/predict.py --weights /path/to/sppb/RF-fold0.joblib --input /path/to/prepared_walks.npy --output /path/to/sppb_predictions.npy
```

CNN·TCN을 실행할 때는 `CNN-fold0.pt`·`TCN-fold0.pt`를, Ridge를 실행할 때는 `Ridge-fold0.joblib`을 가중치 파일로 지정한다. 출력은 기록별 실수 점수이며 반올림하거나 0~12로 자르지 않는다. 주평가를 재현하려면 해당 사람의 기록을 학습에 쓰지 않은 분할 모델로 예측한 다음 그 사람의 5개 출력을 평균한다.

## 자료와 검산

자료는 Caicedo Rodríguez 등의 OlderAdults44이며 CC BY 4.0으로 공개됐다. 보정된 3D Vicon 마커를 쓴 44명 개발자료의 탐색 실험이다. 영상 관절 추출·스마트폰 실행·임상검사 대체는 검증 범위 밖이다. [공식 OlderAdults44 자료](https://data.mendeley.com/datasets/xgw6bg3g8h/1), [측정 방법을 설명한 원논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7701341/)

| 기록 | 확인한 내용 |
|---|---|
| [당시 검산](results/verification.json) | 원본 입력 재구성, 사람 분리, 저장 모델 재추론, 지표 재계산 |
| [이번 배포 검산](../publication-verification.json) | 공개용 모델로 네 방법 모두 220기록을 다시 예측. 새 학습은 없었다. |
