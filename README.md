<div align="center">

<img src="mobile/public/icon-192.png" width="80" alt="해피워크 앱 아이콘">

# 해피워크

**휴대폰으로 어르신의 걸음을 촬영하고, 지난 방문과 비교해 달라진 점을 확인합니다.**

종합설계프로젝트1 · 산학연계프로젝트 · TRICYCLE × 해피에이징

[모바일 앱](mobile/README.md)　·　[서버](backend/README.md)　·　[모델 목록과 다운로드](research/models.md)　·　[보행 연구](research/README.md)　·　[최종 발표](docs/발표자료/최종발표.pptx)

</div>

---

## 프로젝트 배경

노인복지기업 해피에이징은 어르신의 상태에 맞춰 프로그램과 지원을 제공합니다. 여러 어르신을 돌보는 복지사가 기억만으로 한 분 한 분의 걸음이 지난 방문과 어떻게 달라졌는지 짚어내기는 어렵습니다. 담당자가 바뀌면 그동안의 변화를 새 담당자에게 전달하기도 쉽지 않습니다.

해피에이징은 **담당자가 바뀌어도 같은 기준으로 걸음을 기록하고 비교할 방법**을 요청했습니다. 그래서 걷는 모습을 영상으로 분석해 점수로 나타내고, 어르신별로 방문 기록을 모아 볼 수 있는 플랫폼 **해피워크**를 만들었습니다.

## 앱 사용 흐름

| 1. 대상자 선택 | 2. 영상 선택 | 3. 보행 분석 | 4. 결과 비교 |
|:---:|:---:|:---:|:---:|
| <img src="docs/images/happywalk/subject.png" width="202" alt="대상자 상세 화면의 새 보행 영상 분석과 이전 결과 조회 버튼"> | <img src="docs/images/happywalk/video.png" width="202" alt="휴대폰에서 보행 영상을 고르는 화면"> | <img src="docs/images/happywalk/analysis.png" width="202" alt="보행 구간을 찾는 중인 분석 진행 화면"> | <img src="docs/images/happywalk/report.png" width="202" alt="이번 결과와 지난 기록 비교 탭이 있는 분석 결과지"> |
| 어르신을 선택하고 **새 보행 영상 분석**을 누릅니다. | 촬영한 영상을 고르고 **분석 시작**을 누릅니다. | 앱이 걷는 구간을 찾아 관절 움직임을 분석합니다. | **지난 기록 비교**에서 이전 방문과 달라진 점을 확인합니다. |

화면 속 인물과 수치는 발표를 위해 만든 예시입니다. [분석 결과 예시](research/assets/happywalk-result-example.png) · [1분 시연 영상](https://www.youtube.com/watch?v=KUr2vTdcL5E)

## 보행 분석 방법

### 걸음의 차이를 보여 주는 점수

비슷한 속도로 걸어도 한 사람은 무릎을 충분히 굽히고, 다른 사람은 다리를 거의 편 채 걸을 수 있습니다. 이런 차이를 기록하기 위해 골반과 다리의 움직임이 기준 보행과 얼마나 다른지 나타내는 **보행편차지수(GDI)**를 선택했습니다. 앱에서는 영상으로 추정한 좌우 다리의 GDI를 **보행패턴 점수**로 표시합니다.

### 점수와 함께 보는 움직임

결과지에는 점수와 함께 분당 걸음 수, 좌우 걸음 시간, 무릎 움직임 폭이 표시됩니다. 예를 들어 지난번보다 왼쪽 다리의 점수가 낮아졌다면 왼쪽 무릎을 덜 굽혔는지, 양발을 내딛는 시간 차이가 커졌는지도 살펴볼 수 있습니다. 방문 기록이 쌓이면 각 지표의 변화를 그래프로 확인할 수 있습니다.

### 좁은 집에서의 촬영

가정에서는 걷는 사람 옆에 카메라를 놓을 공간이 부족할 수 있습니다. 그래서 실제로 측정한 3차원 보행 기록을 바탕으로 같은 걸음을 여러 방향과 높이에서 가상 촬영해 모델을 학습시켰습니다. 앞이나 뒤에서 촬영한 영상도 보행패턴 점수에 활용하며, 걸음 시간과 무릎 움직임은 옆모습이 보이는 구간에서 분석합니다.

[연구 과정과 주요 결과](research/README.md) · [평가 방법](research/gdi-standards.md)

## 시스템 구조

휴대폰에서 영상 속 관절의 위치를 찾습니다. 원본 영상은 기기에 두고 관절 좌표를 서버로 보내 보행 지표를 계산합니다.

<img width="100%" alt="해피워크 시스템 구성도" src="https://github.com/user-attachments/assets/c6ed72d8-dfa9-462c-83d7-7e1e57a85958" />

## 기술 스택

| 구분 | 사용 기술 | 활용 |
|---|---|---|
| 프론트엔드 | TypeScript, React, Vite, HTML, CSS | 대상자 관리, 영상 분석 요청, 결과 조회 화면 구현 |
| 영상 처리·자세 추출 | MediaPipe Pose Landmarker, Mediabunny, WebAssembly | 브라우저에서 영상 프레임 처리 및 관절 좌표 추출 |
| 모바일 지원 | PWA, Service Worker, Capacitor (Android) | 웹 앱 설치·캐시 및 Android 앱 패키징 구성 |
| 백엔드 | Python 3.12, FastAPI, Uvicorn, Pydantic | REST API, 요청 검증 및 분석 워커 구현 |
| 데이터베이스 | PostgreSQL 17, SQLAlchemy, Psycopg, Alembic | 대상자·검사·분석 결과 저장, ORM 및 DB 마이그레이션 |
| AI·수치 분석 | PyTorch, NumPy, SciPy, einops | 보행패턴 점수 추정과 걸음 지표 계산 |
| 인증 | JWT (PyJWT), Argon2 (pwdlib) | 계정 인증, 토큰 검증 및 비밀번호 해싱 |
| 그래프·보고서 | SVG, Canvas API, Blob API | 보행 지표 시각화 및 한글 PDF 보고서 생성·다운로드 |
| 실행·배포 | Node.js, npm, Docker, Docker Compose, Nginx | 프론트엔드 빌드, 서비스 컨테이너 실행 및 웹·API 프록시 |
| 테스트·CI | Node.js Test Runner, Python unittest, Playwright, GitHub Actions | 단위 테스트, PostgreSQL·API 통합 테스트 및 브라우저 검증 |
| 버전 관리·협업 | Git, GitHub | 코드 관리, 이슈·PR 검토 및 변경 이력 관리 |

## 개발과 연동

| 작업 | 관련 문서 |
|---|---|
| 계정 생성, Docker 실행, DB 설정과 마이그레이션 | [백엔드 안내](backend/README.md) · [API 명세](docs/API_SPEC.md) |
| 영상 처리와 검증 | [모바일 앱](mobile/README.md) · [개발 인계](docs/mobile-pose/handoff.md) · [기기 검증 기록](docs/mobile-pose/stage-7-verification.txt) |
| 분석 요청과 기록 저장 | [AI 모듈과 백엔드 연동](docs/AI_BACKEND_INTEGRATION_DISCUSSION.md) · [측정 저장](docs/API_SPEC.md#7-촬영관절-좌표-기록-저장) · [처리 계약](docs/API_SPEC.md#12-processing-1-측정-저장-계약) |

촬영일은 영상에 기록된 날짜로 자동 설정됩니다. 담당자가 날짜를 수정하면 선택한 날짜로 저장됩니다.

<details>
<summary>구버전 화면과 호환성</summary>

[이전 서버 연동 화면](legacy-ui/)은 `npm run dev:legacy`로 실행합니다. `/design.html`은 분석 시작 시각을 쓰는 `processing-2` 계약을 지원합니다. 기존 4필드 요청을 사용할 때는 같은 요청을 여러 번 보내지 않도록 주의해 주세요.

</details>

## 연구 자료와 이용 조건

[결과보고서 표 2~9의 실험 근거](research/report.md) · [모델별 학습 방법과 다운로드](research/models.md) · [실험 등록부](research/experiments/README.md)

현재 앱은 다각도 모델 A+B와 구간 선택 방식 D를 사용합니다. [모델 파일을 요청](research/models.md#모델-파일-요청)한 뒤 [설치 안내](ai-module/README.md)를 따라 주세요. 기존 CNN은 [공개 파일과 예제](research/models.md#공개한-cnn-실행하기)로 바로 실행할 수 있습니다.

<details>
<summary>2026년 11월 6일 연구 기록과 이전 모델</summary>

| 찾으려는 자료 | 위치 |
|---|---|
| 2026년 11월 6일까지 공개한 실험 코드와 기록 | [이전 실험 보관소](research/archive/README.md) |
| 2026년 11월 고정 평가 모델 | [선별 모델](research/selected/README.md) |
| GDI 편향·정상 가정 라벨 및 모니터링 논문 근거 | [논문 관련 실험](research/paper-related/README.md) |
| 이전 연구 가중치 다운로드 | [2026년 11월 연구 모델 배포](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106) |

</details>

개인정보 보호를 위해 원본 영상과 개인별 관절 좌표, 측정값, 예측값은 공개 자료에서 제외했습니다. 과거 실험의 진행 상태는 각 문서의 작성일을 기준으로 표시했습니다.

이 저장소는 대학 과목 제출을 위한 비상업적 연구 결과를 공유합니다. 원자료와 코드, 모델의 이용 조건은 [출처와 라이선스 안내](research/licenses/README.md)에서 확인할 수 있습니다. 모델 압축 파일에도 안내와 관련 라이선스 원문을 함께 담았습니다.

[중간발표 원고](docs/2026-10-31-interim-presentation.md) · [GDI 추가 공개 13종](research/gdi-batch2-20261102/README.md) · [SPPB·TUG 초기 실험](research/archived-sppb-tug/README.md)

<details>
<summary>GitHub 이슈 작성</summary>

OpenCode에서 `@github-issues 앱의 개선안을 이슈 초안으로 작성해 줘`라고 요청하면 [팀용 이슈 스킬](.opencode/skills/github-issues/SKILL.md)이 기존 이슈를 검색하고 한국어 초안을 작성합니다. 초안을 승인하면 연결된 GitHub 계정으로 이슈를 등록합니다.

</details>
