# 해피워크 · 어르신 보행 분석과 기록 관리

복지사가 휴대폰으로 보행을 촬영하면 해피워크가 좌우 보행패턴 점수와 분당 걸음 수, 걸음 시간, 무릎 움직임을 기록한다. 대상자별로 지난 기록과 이번 결과를 함께 볼 수 있다.

[앱 실행과 배포](mobile/README.md) · [서버 설정](backend/README.md) · [AI 모델 설치](ai-module/README.md) · [보행 연구](research/README.md) · [평가 기준](research/gdi-standards.md)

## 측정 과정

1. **휴대폰**에서 MediaPipe로 영상의 관절 좌표를 추출한다. 원본 영상은 서버로 보내지 않는다.
2. **서버**에서 걸음이 이어지는 구간을 골라 A+B 모델로 좌우 15개 특징을 추정하고 보행편차지수(GDI)를 계산한다. 유효 구간이 없으면 점수를 비우고 재촬영을 안내한다.
3. **결과 화면**에서 좌우 점수와 걸음 지표를 확인한다. 촬영과 분석 결과는 같은 기록에 연결한다. 다른 모델 버전의 점수끼리는 변화량을 계산하지 않는다.

## 연구 결과와 적용 범위

| 비교 | 주요 결과 | 근거 |
|---|---|---|
| 기존 CNN·STT 결합 | Stanford 다리별 평균 절대오차는 개발 692명 5분할에서 **6.52점**, 별도 222명에서 **6.25점** | [평가 분할과 GDI 기준집단](research/gdi-standards.md) |
| 앱 모델 A+B | 같은 222명에서 다리별 오차 **6.64점**. 카메라 앞을 지나가는 보행과 이웃한 구간의 차이를 학습 | [A+B 학습과 고정 촬영](research/experiments/20261220-abq5.md) |
| 연구 후보 A+B + 선택 F | 두 화면을 비교한 187명에서 측면·전후면의 개인 점수 차이가 A+B **6.72점**에서 **5.04점**으로 감소 | [촬영 방향별 정확도와 안정성](research/experiments/20261222-view-selection.md) |

187명은 별도 평가 222명의 일부다. 두 화면의 점수 차이는 촬영 방향에 따른 변동을 뜻한다. 검사실 점수와의 오차나 어르신 개인의 장기 변화 감지 성능은 따로 평가해야 한다. [연구 과정과 모델 선택 이유](research/gdi-research-decisions.md)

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
| AI·수치 분석 | PyTorch, NumPy, SciPy, einops | A+B의 GDI 특징 복원과 걸음 지표 계산, CNN·STT 연구 |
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

앱은 영상에서 읽은 촬영일을 기본값으로 표시한다. 담당자가 날짜를 수정하면 선택한 날짜를 기록에 저장한다.

<details>
<summary>구버전 화면과 호환성</summary>

[이전 서버 연동 화면](legacy-ui/)은 `npm run dev:legacy`로 실행한다. `/design.html`은 분석 시작 시각을 쓰는 `processing-2` 계약을 지원한다. 기존 4필드 요청은 호환용이며 중복 제출 방지 기능이 없다.

</details>

## 연구 자료와 이용 조건

[앱의 A+B 가중치](ai-module/README.md)는 공개 배포본에 포함되지 않는다. 아래 모델 자료는 2026년 11월 6일 보관본이다.

| 찾으려는 자료 | 위치 |
|---|---|
| 전체 실험·모델 코드와 기록 | [전체 실험 보관](research/archive/README.md) |
| 2026년 11월 고정 평가 모델 | [선별 모델](research/selected/README.md) |
| GDI 편향·정상 가정 라벨 및 모니터링 논문 근거 | [논문 관련 실험](research/paper-related/README.md) |
| 이전 연구 가중치 다운로드 | [2026년 11월 연구 모델 배포](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106) |

원본 영상, 개인별 좌표·정답·예측과 학습 중간 파일은 공개하지 않는다. 과거 실험의 상태는 각 문서 작성일을 기준으로 한다.

**대학 과목 제출을 위한 비상업적 연구 결과를 공유하는 저장소다.** 원자료·기존 코드·모델의 출처별 이용 조건은 [출처·라이선스·수정 안내](research/licenses/README.md)를 따른다. 같은 안내와 관련 라이선스 원문을 각 모델 압축에도 동봉했다.

[중간발표 원고](docs/2026-10-31-interim-presentation.md) · [GDI 추가 공개 13종](research/gdi-batch2-20261102/README.md) · [SPPB·TUG 초기 실험](research/archived-sppb-tug/README.md)

## GitHub 이슈 작성

OpenCode에서 `@github-issues 앱의 개선안을 이슈 초안으로 작성해 줘`라고 요청하면 [팀용 이슈 스킬](.opencode/skills/github-issues/SKILL.md)이 기존 이슈를 검색하고 한국어 초안을 작성한다. 초안을 승인한 뒤에만 새 이슈를 등록하며, 등록하려면 해당 저장소에 이슈를 작성할 수 있는 GitHub 연결이 필요하다.
