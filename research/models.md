# 해피워크 모델 목록

[연구 목차](README.md) · [결과보고서 표 2~9](report.md) · [실험 등록부](experiments/README.md) · [모델 파일 요청](#모델-파일-요청)

**현재 앱은 A+B로 점수를 계산하고 D 방식으로 보행 구간을 고릅니다.** 최종 발표에서 소개한 N8은 옆모습을 분석했던 이전 모델입니다. 두 버전 모두 코드를 볼 수 있고 가중치는 별도로 요청해야 합니다. 바로 실행해 보려면 [공개한 CNN 예제](#공개한-cnn-실행하기)부터 시작하세요.

## 앱에 사용한 모델과 연구 후보

| 모델 | 어떤 문제를 다뤘나 | 코드와 파일 |
|---|---|---|
| 현재 앱 **A+B** | [카메라 앞을 지나가는 모습과 이웃한 구간의 차이](experiments/20261220-abq5.md)를 함께 학습했습니다. 하체 관절점으로 다리별 특징 15개를 추정해 GDI를 계산합니다. | [추론 코드](../ai-module/ab_gdi.py) · [가중치 10개 목록](../ai-module/ab_weights.json) · [설치 방법](../ai-module/README.md#모델-폴더-연결) |
| 구간 선택 **D** | 정지하거나 관절이 잘 보이지 않는 구간을 제외합니다. [같은 영상을 두 가지 방법으로 비교했습니다.](experiments/20261220-walk-d.md) | [구간 선택 코드](../ai-module/walk_d.py)로 동작합니다. 별도 가중치는 없습니다. |
| 발표용 **N8** | 정상 성인 8명의 영상을 추가해 학습했습니다. 옆모습이 이어지는 길이에 따라 124·62·48프레임 중 가능한 가장 긴 구간을 중앙에서 고릅니다. [최종 발표 17쪽](../docs/발표자료/최종발표.pptx) | [당시 코드](https://github.com/youngni05/gait-scoring/blob/42f1694291689cd0d86e3e67733da39496c5786c/ai-module/gdi_adapter.py) · [설치 방법](https://github.com/youngni05/gait-scoring/blob/42f1694291689cd0d86e3e67733da39496c5786c/ai-module/README.md#모델-폴더-연결) |
| 기존 **CNN·STT 결합** | 여러 구간의 예측을 평균하고 좌우 차이를 보정했습니다. [개발 692명과 별도 평가 222명](gdi-standards.md)에서 비교한 기준 모델입니다. | [추론 코드와 입력 형식](selected/frozen-gdi/README.md) · [54개 가중치 다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-snapshot-20261106/gdi-frozen54-20261106.tar.gz) |
| 논문용 **정상 성인 64명 추가** | 정상 보행 영상에 학습 목표 100점을 부여했습니다. [기존 모델과 보정 방식을 비교했습니다.](paper-related/README.md) | [입력과 보정 방법](paper-related/normal100-models/README.md) · [75개 가중치 다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-snapshot-20261106/gdi-normal100-paper75-20261106.tar.gz) |

가중치는 모델이 학습한 값입니다. 같은 CNN이라도 학습 자료와 입력 길이가 바뀌면 필요한 파일이 달라집니다. 64명을 추가한 논문용 파일로 N8을 실행할 수는 없습니다.

## 모델 파일 요청

1. [GitHub에서 모델 요청 이슈 열기](https://github.com/youngni05/gait-scoring/issues/new?title=%5B%EB%AA%A8%EB%8D%B8%20%EC%9A%94%EC%B2%AD%5D%20%EB%AA%A8%EB%8D%B8%EB%AA%85%EA%B3%BC%20%EB%B2%84%EC%A0%84&body=%EC%9A%94%EC%B2%AD%ED%95%A0%20%EB%AA%A8%EB%8D%B8%EA%B3%BC%20%EB%B2%84%EC%A0%84%20%0A%0A%EC%82%AC%EC%9A%A9%20%EB%AA%A9%EC%A0%81%20%0A%0A%ED%95%84%EC%9A%94%ED%95%9C%20%ED%8C%8C%EC%9D%BC%20%EB%98%90%EB%8A%94%20%EC%8B%A4%ED%96%89%20%ED%99%98%EA%B2%BD%20%0A%0A%E2%80%BB%20%EA%B3%B5%EA%B0%9C%20%EC%9D%B4%EC%8A%88%EC%9E%85%EB%8B%88%EB%8B%A4.%20%EA%B0%9C%EC%9D%B8%EC%A0%95%EB%B3%B4%2C%20%EC%97%B0%EB%9D%BD%EC%B2%98%2C%20%EC%98%81%EC%83%81%2C%20%EC%A2%8C%ED%91%9C%2C%20%EC%B8%A1%EC%A0%95%EA%B0%92%EC%9D%80%20%EC%98%AC%EB%A6%AC%EC%A7%80%20%EB%A7%88%EC%84%B8%EC%9A%94.)
2. 제목에 모델명과 버전을 적고 본문에 사용 목적과 필요한 파일을 적어 주세요. 현재 앱은 `A+B / ab-d-20261220`, 발표용은 `N8 / n8-native62-package-20261207`입니다.
3. 연구 후보는 아래 실험 링크와 비교표의 모델명을 함께 적어 주세요. 자료별 이용 조건에 따라 제공 가능한 파일과 전달 방법이 달라집니다.

이슈는 누구나 볼 수 있습니다. **이름, 연락처, 영상, 관절 좌표, 개인별 측정값은 올리지 마세요.** 비공개 가중치를 이슈에 첨부하지 마세요.

A+B를 받았다면 `main0.tar`부터 `main4.tar`까지 한 폴더에 두고 [설치 도구](../ai-module/prepare_ab.py)를 실행합니다. 도구가 다섯 묶음에서 두 파일씩 꺼내 SHA-256을 확인합니다. N8은 당시 앱 버전과 모델 패키지가 함께 필요합니다. 앱이 검사하는 가중치는 세 입력 길이를 합쳐 162개입니다.

## 공개한 CNN 실행하기

[기존 결합 모델 압축 파일](https://github.com/youngni05/gait-scoring/releases/download/research-snapshot-20261106/gdi-frozen54-20261106.tar.gz)을 풀고 `gdi-frozen54-20261106` 폴더에서 아래 명령을 실행하세요. Python 3.12 환경에서 확인했습니다. 합성 입력 한 구간으로 CNN의 실행과 좌우 출력 형식을 확인합니다.

```bash
python -m pip install -r requirements.txt
python -c "import numpy as np; np.savez('example-input.npz', x=np.zeros((1,2,124,12), dtype=np.float32))"
python predict.py --input example-input.npz --out example-result.npz --mode cnn_bag
python -c "import numpy as np; print(np.load('example-result.npz')['prediction'].shape)"
```

마지막 줄에 `(1, 2)`가 나오면 한 기록에 대해 좌우 값이 하나씩 나온 것입니다. 예제의 모든 입력값은 0이므로 점수 자체에는 보행 분석의 의미가 없습니다. 다시 실행할 때는 새 출력 파일명을 사용하세요.

실제 분석에는 구간별로 좌우 다리의 124프레임, 프레임당 특징 12개가 필요합니다. 영상 파일을 그대로 넣을 수 없습니다. 전체 결합을 실행하려면 [STT 소스 준비와 실행 방법](selected/frozen-gdi/README.md)을 따르세요. [논문용 모델](paper-related/normal100-models/README.md)은 같은 형식의 입력을 쓰며 보정 방법을 선택할 수 있습니다.

## 다른 연구 후보를 비교한 과정

| 연구 질문 | 비교한 모델과 판단 근거 |
|---|---|
| 측면 모델을 여러 방향에 적용할 수 있을까? | [P1·P2·P3와 Q5](experiments/20261220-abq5.md)에서 기존 모델을 더 학습하거나 새로 학습했을 때의 차이와 다리의 움직임을 먼저 복원했을 때의 효과를 비교했습니다. |
| 점수를 직접 예측할까, 중간 특징을 거칠까? | [D0·D1·Q5·R5](experiments/20261220-gdi-feature-comparison.md)에서 사람 간 순위와 각도별 점수 차이를 함께 살폈습니다. D0와 D1은 앱의 구간 선택 D와 별개입니다. |
| 정면이나 뒷모습만 따로 처리할까? | [F와 E의 선택 조건과 결과](experiments/20261222-view-selection.md)를 비교했습니다. F는 전후면의 오차를 줄였지만 Stanford 별도 평가 전체에서는 A+B의 오차가 더 작았습니다. |
| 관절 사이의 관계나 합성 보행을 활용할 수 있을까? | [BA-STGCN·MotionAGFormer](experiments/20261213-graph-mix.md)와 [GaitNet으로 만든 보행](experiments/20261214-gaitnet.md)을 각각 비교했습니다. |
| GDI가 놓치는 움직임이 있을까? | [균형·보행 검사와의 비교](experiments/20261220-poma-ab.md)와 [특징별 학습 비중을 바꾼 실험](experiments/20261220-feature-balance-training.md)에서 확인했습니다. |

위 후보는 공개한 실험 기록을 중심으로 정리했습니다. 학습 코드와 가중치가 필요한 경우 [모델 파일 요청](#모델-파일-요청) 절차를 이용하세요.

## 이전 실험의 다운로드 파일

초기 695명 실험과 이후 692명 다구간 평가는 참여자와 구간을 고른 방식이 다릅니다. 각 실험 이름을 누르면 입력과 비교 조건을 볼 수 있습니다.

| 실험 기록 | 가중치 |
|---|---|
| [초기 1D-CNN](2026-10-30-cnn-baseline695/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-initial-models-20261101/cnn-initial695-weights.tar.gz) |
| [MotionBERT 부분 학습](2026-10-30-motionbert695/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-initial-models-20261101/motionbert-initial695-weights.tar.gz) |
| [고정 CNN과 MotionBERT의 잔차 보정](gdi-batch2-20261102/experiments/cnn-frozen-residual692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cnn-frozen-residual692-20261102.tar.gz) |
| [CNN과 MotionBERT 특징 결합](gdi-batch2-20261102/experiments/cnn-motionbert-fusion692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cnn-motionbert-fusion692-20261102.tar.gz) |
| [한 방문의 여러 구간을 쓰는 CNN](gdi-batch2-20261102/experiments/cnn-multiwindow692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cnn-multiwindow692-20261102.tar.gz) |
| [선행연구와 같은 입력을 쓰는 CNN](gdi-batch2-20261102/experiments/cnn-paper-input692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cnn-paper-input692-20261102.tar.gz) |
| [방문별 평균 오차를 학습한 CNN](gdi-batch2-20261102/experiments/cnn-record-loss692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cnn-record-loss692-20261102.tar.gz) |
| [175명으로 학습한 출력층](gdi-batch2-20261102/experiments/cpu-head175/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-cpu-head175-20261102.tar.gz) |
| [695명 자료로 비교한 랜덤 포레스트와 CNN](gdi-batch2-20261102/experiments/fusion695/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-fusion695-20261102.tar.gz) |
| [관절점 누락을 가정한 추가 학습](gdi-batch2-20261102/experiments/missing-augmentation/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-missing-augmentation-20261102.tar.gz) |
| [GDI 점수 구간별 확률 예측](gdi-batch2-20261102/experiments/probability-bands692/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-probability-bands692-20261102.tar.gz) |
| [걸음의 반복성과 관절 검출률 비교](gdi-batch2-20261102/experiments/rhythm-pooling/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-rhythm-pooling-20261102.tar.gz) |
| [243프레임 Ridge 회귀](gdi-batch2-20261102/experiments/ridge243/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-ridge243-20261102.tar.gz) |
| [사람마다 학습 비중을 조절한 Ridge 회귀](gdi-batch2-20261102/experiments/weighted-ridge/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-weighted-ridge-20261102.tar.gz) |
| [입력 구간의 위치와 정규화 방법 비교](gdi-batch2-20261102/experiments/window-ablation/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-gdi-half-20261102/gdi-window-ablation-20261102.tar.gz) |
| [신체기능검사 SPPB](archived-sppb-tug/2026-10-30-sppb-older44/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-functional-archive-20261102/sppb-archived-models-20261102.tar.gz) |
| [일어나 걸어갔다 돌아오는 시간 TUG](archived-sppb-tug/2026-10-30-tug-opencap298/README.md) | [다운로드](https://github.com/youngni05/gait-scoring/releases/download/research-functional-archive-20261102/tug-archived-models-20261102.tar.gz) |

[파일별 SHA-256](release-files.csv) · [출처와 이용 조건](licenses/README.md) · [이전 실험 보관소](archive/README.md)

공개 파일은 대학 과목의 비상업적 연구 결과입니다. 전체 학습을 재현하려면 실험별 원자료와 전처리 환경이 필요합니다. 개인별 좌표와 정답, 학습 명단은 배포본에서 제외했습니다.
