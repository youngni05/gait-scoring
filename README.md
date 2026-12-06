# gait-scoring

# 어르신 보행 분석 및 기록 관리 시스템

## GitHub 이슈 작성

OpenCode에서 `@github-issues 앱의 개선안을 이슈 초안으로 작성해 줘`라고 요청하면 [팀용 이슈 스킬](.opencode/skills/github-issues/SKILL.md)이 기존 이슈를 검색하고 한국어 초안을 작성합니다. 초안을 승인한 뒤에만 새 이슈를 등록하며, 등록하려면 해당 저장소에 이슈를 작성할 수 있는 GitHub 연결이 필요합니다.

## 팀 앱 실행

휴대폰에서 관절 좌표를 추출하고 팀 서버에서 Python으로 분석한다. 대상자와 결과지는 한 PostgreSQL 데이터베이스에 저장한다. [팀 앱 실행과 배포](mobile/README.md)

## 서비스 개요

어르신의 보행 영상에서 관절 좌표를 추출하고, AI 기반 보행 분석과
측정 기록 관리를 지원하는 시스템입니다.

복지사가 어르신의 정보를 관리하고 보행 측정 결과를 확인하며,
이전 기록과 비교해 보행 상태의 변화를 살펴볼 수 있도록 돕는 것을 목표로 합니다.

원본 영상은 서버로 전송하지 않고 앱에서 추출한 관절 좌표를 활용하도록 설계합니다.
현재 보행 편차 지수(GDI) 예측을 중심으로 AI 모델을 연구하고,
모바일 영상 처리와 백엔드 기능을 개발하고 있습니다.

## 프로젝트 배경

어르신의 보행 상태를 지속적으로 살펴보기 위해서는 한 번의 평가뿐 아니라
측정 결과를 기록하고 이전 상태와 비교할 수 있는 환경이 필요합니다.
그러나 정해진 검사를 준비하고 반복 수행하는 과정은
측정 대상자와 담당자 모두에게 부담이 될 수 있습니다.

본 프로젝트는 이러한 부담을 줄일 수 있는 방법으로
카메라로 촬영한 보행 영상의 활용 가능성에 주목했습니다.
영상에서 추출한 관절 움직임으로 보행 상태와 관련된 평가값을 추정하고,
측정 기록을 관리하는 시스템을 구현하고자 합니다.

이를 통해 복지 현장에서 어르신의 보행 상태를 살펴보고
변화를 추적하는 업무를 지원하는 것을 목표로 합니다.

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
| AI·수치 분석 | PyTorch, NumPy, SciPy, einops | CNN·STT 기반 GDI 예측과 관절 좌표·보행 지표 계산 |
| 인증 | JWT (PyJWT), Argon2 (pwdlib) | 계정 인증, 토큰 검증 및 비밀번호 해싱 |
| 그래프·보고서 | SVG, Canvas API, Blob API | 보행 지표 시각화 및 한글 PDF 보고서 생성·다운로드 |
| 실행·배포 | Node.js, npm, Docker, Docker Compose, Nginx | 프론트엔드 빌드, 서비스 컨테이너 실행 및 웹·API 프록시 |
| 테스트·CI | Node.js Test Runner, Python unittest, Playwright, GitHub Actions | 단위 테스트, PostgreSQL·API 통합 테스트 및 브라우저 검증 |
| 버전 관리·협업 | Git, GitHub | 코드 관리, 이슈·PR 검토 및 변경 이력 관리 |

## 시스템 구조
<img width="2562" height="1439" alt="image" src="https://github.com/user-attachments/assets/c6ed72d8-dfa9-462c-83d7-7e1e57a85958" />



## 구버전 서버 연동 화면과 백엔드

[서버 연동 화면](legacy-ui/)은 `npm run dev:legacy`로 별도 실행한다. 아래 계정·기록 API는 이 화면에서 사용한다. [현재 앱](mobile/)은 같은 팀 백엔드에 좌표를 제출하고 저장된 상세 결과를 읽는다.

FastAPI·PostgreSQL 백엔드의 Docker 실행, 환경변수, 마이그레이션 및 최초 복지사 계정 생성은
[백엔드 README](backend/README.md)를 참고하세요. 요청·응답 예시는 [API 명세](docs/API_SPEC.md)에 있습니다.

현재 로그인, 어르신 등록·조회·수정, 관절 좌표 저장, 촬영 목록·저장된 분석 결과 조회를 제공합니다.
앱에서 좌표를 추출하며 원본 영상은 서버로 보내지 않습니다. 현재 앱의 촬영은 팀 워커가 분석하고 결과를 같은 촬영 기록에 연결합니다.

현재 앱은 촬영일을 영상에서 읽어 기본값으로 표시하고, 사용자가 수정하면 선택한 날짜를 촬영 기록에 저장합니다. 이전 팀 화면은 `npm run dev:legacy`로 실행합니다. `/design.html`은 분석 시작 시각을 쓰는 `processing-2` 계약을 지원합니다.
기존 4필드 요청은 호환용으로 유지되며 중복 제출 방지가 없습니다. 두 요청의 검증·오류·재시도 차이는
[API 명세의 측정 저장](docs/API_SPEC.md#7-촬영관절-좌표-기록-저장)과 [신규 계약](docs/API_SPEC.md#12-processing-1-측정-저장-계약)에 정리했습니다.

AI 모듈 연동에서 확정된 요구사항과 남은 논의는 [AI–백엔드 협의 문서](docs/AI_BACKEND_INTEGRATION_DISCUSSION.md)를 참고하세요.

## 모바일 영상 처리 개발

현재 화면의 실행 방법은 [모바일 앱 안내](mobile/README.md)에 있습니다. 이전 [영상 처리 시험·Android 빌드 기록](legacy-ui/README.md)은 구버전 자료입니다.
현재 구현 범위·담당자별 계약·호출 예시는 [인계 가이드](docs/mobile-pose/handoff.md), PC 실측과 실기기 보류 항목은 [7단계 검증 기록](docs/mobile-pose/stage-7-verification.txt)에 정리했습니다.
연구 모델 코드와 모바일 앱 실행은 별도입니다.

2026-11-06: 지금까지 보존된 실험 코드·설정·집계 기록을 정리하고, 현재 선별 구성과 논문 관련 모델을 분리했다.

| 찾으려는 자료 | 위치 |
|---|---|
| 전체 실험·모델 코드와 기록 | [전체 실험 보관](research/archive/README.md) |
| 현재 선별 후보·고정 평가 모델 | [선별 모델](research/selected/README.md) |
| GDI 편향·정상 가정 라벨 및 모니터링 논문 근거 | [논문 관련 실험](research/paper-related/README.md) |
| 추론용 가중치 다운로드 | [이번 모델 배포](https://github.com/youngni05/gait-scoring/releases/tag/research-snapshot-20261106) |

원본 영상·개인별 좌표·정답·예측·학습 중간 파일은 공개 대상에서 제외했다. 선별 목록은 기존 고정 모델과 비교 후보를 구분한 것이며, 임상 사용을 확정한 최종 모델의 선언은 아니다. 보관한 각 실험의 상태는 해당 문서의 마지막 확인 시점을 따른다. 아래 과거 안내의 연구 중단·공개 범위 표시는 당시 기록이다.

**대학 과목 제출을 위한 비상업적 연구 결과를 공유하는 저장소다.** 원자료·기존 코드·모델의 출처별 이용 조건은 [출처·라이선스·수정 안내](research/licenses/README.md)를 따른다. 같은 안내와 관련 라이선스 원문을 각 모델 압축에도 동봉했다.

카메라로 촬영한 보행 정보에서 상태 관련 평가값을 추정할 수 있는지 연구하는 프로젝트다. 정해진 검사를 준비하고 반복 수행하는 부담을 줄이고, 장기적으로 결과 기록과 이전 상태 비교를 지원하는 시스템을 목표로 한다.

현재 연구의 중심은 **GDI(보행 편차 지수) 예측**이다. SPPB·TUG 예측은 이전에 진행한 탐색 연구이며, GDI 중심으로 방향을 전환해 **현재 후속 실험을 중단한 상태**다. 완료한 실험의 코드·결과·모델은 연구 이력으로 보존한다. 일상 촬영·고령자 현장 적용·개인의 시간에 따른 변화 감지까지 검증한 상태는 아니다.

- 프로젝트 저장소: [youngni05/gait-scoring](https://github.com/youngni05/gait-scoring)
- [방향 전환 이후 중간발표 흐름과 원고](docs/2026-10-31-interim-presentation.md): 전환 이유, 목표 시스템, 데이터 제약, 실험과 진행 상황을 정리했다.

- [보행 연구의 다섯 주제와 현재까지의 답](research/README.md)에서 주제 선택 근거, GDI 추정 방법, 제약 환경 테스트, 결과 검증, GDI 보완 지표를 살펴볼 수 있다.
- [GDI 추가 공개 2차 — 13종](research/gdi-batch2-20261102/README.md): 미공개 완료 실험 계열 25종 중 날짜순 앞쪽 절반을 올림해 공개했다. 선택·보류 목록, 코드·결과와 라이선스를 동봉한 모델을 연결한다.
- [SPPB·TUG 과거 실험 — 현재 중단](research/archived-sppb-tug/README.md): 실제 점수·시간 예측의 대표 실험을 하나씩 보존했다. 현재 연구의 중심은 GDI다.
