# 팀 분석 모델 준비

현재 앱에서는 팀 서버의 Python 워커가 이 모듈을 호출한다. 앱·계정·DB 실행 방법은 [팀 앱 안내](../mobile/README.md)에 있다. 아래 설치 명령은 모델 파일과 소스 준비에 사용한다. Docker 워커에는 Python 의존성이 이미지에 포함된다.

## 최초 설치

Windows에서 Node.js 22.20 이상, Python 3.12, Git, Chrome 또는 Edge를 준비한다. 명령은 이 브랜치를 복제한 저장소의 루트에서 실행한다.

```powershell
npm.cmd ci
npm.cmd run build:mobile
py -3.12 -m venv .venv
$teamPython = '.\.venv\Scripts\python.exe'
& $teamPython -m pip install -r ai-module/requirements.txt
& $teamPython -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
$teamAssets = Join-Path $env:USERPROFILE 'gait-scoring-models'
& $teamPython ai-module/prepare_assets.py --assets $teamAssets
```

설치 도구가 MediaPipe Full·Heavy 모델과 Stanford 전처리 원본을 내려받아 SHA-256을 검사한다. 관절 모델만 준비하려면 `--pose-only`를 붙인다.

## 모델 폴더 연결

서버 `.env`에서 `GAIT_MODEL_DIR`를 위 모델·전처리 폴더로, `GAIT_N8_PACKAGE_DIR`를 별도 보관한 `n8-native62-package-20261207` 폴더로 지정한다. 워커는 시작할 때 n8_s0 패키지의 코드, 모델 목록, 앱에서 쓰는 162개 가중치를 검증한다.

앱은 측면 보행 한 구간의 관측 시각 안에서 30 Hz 좌표를 만들고 124·62·48프레임 중 가능한 가장 긴 길이로 중앙을 잘라 좌우 점수를 계산한다. 48프레임 미만이면 보류한다. 과거 64프레임 결과는 저장된 점수와 사용 길이를 그대로 표시한다. 모델 버전이 다른 기록 사이에서는 GDI 변화 비교를 보류한다.

같은 유효 구간에 원본 124프레임이 있고 `GAIT_MODEL_DIR/gdi-frozen54-20261106`에 기존 54개 가중치가 있으면 종전 중앙 124프레임으로 참고 점수도 계산한다. 참고 가중치가 없으면 대표 점수만 제공한다. 기존 참고 가중치는 위 설치 명령에 `--with-baseline`을 추가해 받을 수 있다.

## 합성 좌표로 연결 시험

위에서 설치한 Python 환경을 활성화하고 `ai-module` 폴더에서 다음 명령을 실행한다. 첫 명령은 한 구간의 합성 관절 좌표를 분석하고, 두 번째 명령은 합성 방문 기록을 비교한다.

```powershell
python cli.py fixtures/request-v2.json
python history_cli.py fixtures/history-synthetic.json
```

HTTP 연결을 시험할 때는 `python server.py --port 8877`로 로컬 서버를 시작한다. 같은 폴더에서 다른 터미널을 열고 `python client/backend_example.py fixtures/request-v2.json`을 실행한다. 방문 비교는 `python client/backend_example.py fixtures/history-synthetic.json --operation compare-history`로 확인한다. 분석 응답은 `ai-analysis/2`, 방문 비교 응답은 `ai-history-comparison/1` 형식이다.

2026년 11월 19일 버전을 재현할 때는 당시 서버와 합성 예제가 함께 들어 있는 [팀 연동 시험 ZIP](./ai-module-integration.zip)을 사용한다. 현재 배포판 검증에는 위 명령과 현재 소스 파일을 사용한다.
