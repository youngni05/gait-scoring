# 해피워크 · 어르신 보행 분석과 기록 관리

해피워크는 어르신의 걸음을 영상으로 분석하고 방문별로 기록하는 앱입니다. 복지사는 휴대폰으로 걷는 모습을 촬영한 뒤 지난 방문과 비교해 걸음이 어떻게 달라졌는지 살펴볼 수 있습니다.

[앱 실행과 배포](mobile/README.md) · [서버 설정](backend/README.md) · [AI 모델 설치](ai-module/README.md) · [보행 연구](research/README.md)

## 프로젝트 배경

어르신의 걸음이 지난번보다 느려 보여도 기억만으로는 얼마나 달라졌는지 설명하기 어렵습니다. 매번 별도의 검사 도구를 준비하고 여러 동작을 반복하는 일도 부담이 될 수 있습니다.

해피워크에서는 평소처럼 걷는 모습을 짧게 촬영하면 매번 같은 항목으로 결과를 확인할 수 있습니다. 예를 들어 지난번과 분당 걸음 수가 비슷해도 왼발과 오른발로 한 걸음을 내딛는 데 걸리는 시간은 달라질 수 있습니다. 복지사는 두 기록을 나란히 보면서 어느 쪽에서 차이가 생겼는지 확인할 수 있습니다.

## 촬영부터 지난 기록 비교까지

1. **대상자 선택과 촬영**　어르신을 등록하거나 목록에서 선택한 뒤 걷는 모습을 촬영합니다. 이미 촬영한 영상을 불러와 촬영일을 확인할 수도 있습니다.
2. **걸음 분석**　휴대폰에서 영상 속 관절의 위치를 찾고, 원본 영상은 기기에 둔 채 관절 좌표를 서버로 보냅니다. 서버는 걸음이 이어지는 구간을 찾아 분석합니다.
3. **결과 확인**　이번 결과를 지난 방문의 수치와 비교합니다. 기록이 쌓이면 첫 측정 이후의 흐름도 함께 살펴볼 수 있습니다.

## 결과 화면

| 항목 | 확인할 수 있는 내용 |
|---|---|
| 보행패턴 점수 | 왼쪽과 오른쪽 다리의 움직임이 기준 보행과 얼마나 비슷한지 보여 줍니다. |
| 분당 걸음 수 | 1분에 몇 걸음을 내딛는지 추정합니다. |
| 좌우 걸음 시간 | 왼발과 오른발로 각각 한 걸음을 내딛는 데 걸리는 시간을 비교합니다. |
| 무릎 움직임 폭 | 걸을 때 양쪽 무릎을 각각 얼마나 굽혔다 펴는지 각도로 보여 줍니다. |

## 보행 연구

같은 걸음도 옆에서 찍으면 무릎을 굽히는 모습이 잘 보이고, 앞에서 찍으면 두 다리가 좌우로 움직이는 모습이 잘 보입니다. 저희는 복지사가 매번 같은 위치에서 촬영하기 어려운 점을 고려해 여러 방향에서 본 보행 자료로 분석 모델을 학습시켰습니다.

연구에서는 영상으로 추정한 보행패턴 점수가 검사실 측정값과 얼마나 가까운지, 같은 걸음을 다른 방향에서 촬영해도 점수가 얼마나 비슷한지 살펴봤습니다.

[주요 연구 결과](research/README.md) · [촬영 방향에 따른 점수 차이](research/experiments/20261222-view-selection.md) · [평가 인원과 점수 계산 방법](research/gdi-standards.md)

## 프로젝트 정보

| 구분 | 내용 |
|---|---|
| 과목 | 종합설계프로젝트1 |
| 프로젝트 유형 | 산학연계프로젝트 |
| 팀명 | TRICYCLE |
| 산학연계기업 | 해피에이징 |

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

## 시스템 구조

<img width="2562" height="1439" alt="해피워크 시스템 구성도" src="https://github.com/user-attachments/assets/c6ed72d8-dfa9-462c-83d7-7e1e57a85958" />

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

아래 자료는 2026년 11월 6일에 보관한 연구 기록입니다. 현재 앱을 실행하려면 [AI 모델 설치 안내](ai-module/README.md)에 따라 별도의 모델 파일을 준비해 주세요.

| 찾으려는 자료 | 위치 |
|---|---|
| 전체 실험·모델 코드와 기록 | [전체 실험 보관](research/archive/README.md) |
| 2026년 11월 고정 평가 모델 | [선별 모델](research/selected/README.md) |
| GDI 편향·정상 가정 라벨 및 모니터링 논문 근거 | [논문 관련 실험](research/paper-related/README.md) |
| 이전 연구 가중치 다운로드 | [2026년 11월 연구 모델 배포](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106) |

개인정보 보호를 위해 원본 영상과 개인별 관절 좌표, 측정값, 예측값은 공개 자료에서 제외했습니다. 과거 실험의 진행 상태는 각 문서의 작성일을 기준으로 표시했습니다.

이 저장소는 대학 과목 제출을 위한 비상업적 연구 결과를 공유합니다. 원자료와 코드, 모델의 이용 조건은 [출처와 라이선스 안내](research/licenses/README.md)에서 확인할 수 있습니다. 모델 압축 파일에도 안내와 관련 라이선스 원문을 함께 담았습니다.

[중간발표 원고](docs/2026-10-31-interim-presentation.md) · [GDI 추가 공개 13종](research/gdi-batch2-20261102/README.md) · [SPPB·TUG 초기 실험](research/archived-sppb-tug/README.md)

## GitHub 이슈 작성

OpenCode에서 `@github-issues 앱의 개선안을 이슈 초안으로 작성해 줘`라고 요청하면 [팀용 이슈 스킬](.opencode/skills/github-issues/SKILL.md)이 기존 이슈를 검색하고 한국어 초안을 작성합니다. 초안을 승인하면 연결된 GitHub 계정으로 이슈를 등록합니다.
