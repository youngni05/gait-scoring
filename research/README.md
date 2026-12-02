# 보행 영상에서 걸음의 차이를 읽기까지

집에서 찍은 짧은 보행 영상으로 어떻게 걷는지, 지난 방문과 무엇이 달라졌는지 알아보는 연구다. 보행편차지수(GDI)는 관절 움직임이 기준 보행에서 얼마나 벗어나는지 나타내며, 정상 참조집단의 평균은 100점이다.

<p align="center">
  <img src="assets/happywalk-result-example.png" width="330" alt="해피워크 발표용 결과 화면. 왼쪽 GDI 71.0점, 오른쪽 75.8점과 분당 걸음 수, 좌우 걸음 시간, 무릎 움직임 폭이 표시된다.">
</p>

**앱 결과 화면 예시.** 해피워크는 영상에서 추정한 좌우 GDI와 걸음 시간을 함께 보여준다. [영상에서 추정한 점수는 검사실 측정값과 얼마나 가까웠을까?](questions/04-validation.md)

## 다섯 가지 연구 질문

| 연구 질문 | 현재까지의 답 |
|---|---|
| [왜 관절 움직임을 살펴봤나?](questions/01-assessment.md) | 짧은 보행 기록으로 신체기능검사 결과를 일부 설명할 수 있었다. 그래서 걷는 동안 관절 움직임이 기준 보행에서 얼마나 벗어나는지를 우선 평가하기로 했다. |
| [영상으로 좌우 GDI를 어떻게 추정했나?](questions/02-gdi-estimation.md) | 측면 영상에서 얻은 관절 움직임을 검사실 GDI와 짝지어 학습하고, 여러 구간과 두 모델의 예측을 합쳐 좌우 GDI를 추정했다. |
| [짧은 왕복 보행도 분석할 수 있나?](questions/03-home-measurement.md) | 짧은 왕복에서도 분석 가능한 구간이 있었지만, 촬영 각도·다리 가림·직선 길이에 따라 일부 측정이 달라지거나 보류됐다. |
| [점수와 변화는 얼마나 잘 맞았나?](questions/04-validation.md) | 별도 평가 222명에서 검사실 GDI와의 평균 절대오차는 6.25점이었다. 반복 방문에서는 검사실 GDI의 큰 변화를 일부 따라갔지만 작은 변화는 구별하기 어려웠다. 보호자 설문에서 보행능력이 떨어졌을 때 예측도 낮아진 비율은 사람별 평균 39.7%였다. |
| [GDI와 함께 무엇을 보면 좋을까?](questions/05-complementary-measures.md) | 비슷한 속도에서도 GDI가 기능 차이를 일부 구별했고, GDI가 비슷한 사람도 속도·리듬·무릎 움직임은 달랐다. |

[실험 등록부 · 진행 상태와 상세 기록](experiments/README.md) · [전체 실험 기록](archive/README.md) · [논문 관련 실험](paper-related/README.md) · [모델 비교 결과](selected/README.md) · [모델 다운로드](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106)
