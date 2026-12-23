# 팀 분석 모델 준비

현재 앱은 **A+B 가중치 10개**가 필요합니다. [모델 파일 요청](../research/models.md#모델-파일-요청)에서 버전 `ab-d-20261220`을 지정해 주세요. 아래 `prepare_assets.py` 명령은 관절 추출 모델과 전처리 코드를 준비합니다. A+B는 [모델 폴더 연결](#모델-폴더-연결) 단계에서 따로 설치합니다.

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

서버 `.env`의 `GAIT_MODEL_DIR`를 위 모델·전처리 폴더로 지정한다. A+B 가중치는 공개 저장소에 포함하지 않는다. 보관된 연구용 `main0.tar`부터 `main4.tar`까지 들어 있는 폴더를 `$archiveDir`에 지정하고 다음 명령을 실행한다.

```powershell
& $teamPython ai-module/prepare_ab.py $archiveDir $teamAssets
```

이 명령은 `ab_weights.json`에 지정한 10개 파일만 확인해 `$teamAssets/ab-d-20261220`에 설치한다. 워커는 시작 시 무결성을 다시 검사한다. 가중치가 없으면 시작하지 않는다. 기존 워커와 새 워커의 결과 표시 방식이 다르므로 배포 시 API·워커·모바일을 함께 갱신한다. DB 스키마는 그대로 쓴다.

## 앱의 GDI 분석

팀 앱에서 새로 접수한 영상은 관절 좌표의 원본 시각을 기준으로 연속 구간마다 30Hz로 맞춘다. D는 15프레임 동안 골반 대비 무릎과 발목의 움직임이 다리 길이의 5% 미만인 부분을 제외한다. 관절 검출이 끊긴 곳은 이어 붙이지 않는다. 124프레임씩 31프레임 간격으로 검사하고, 80% 이상 프레임에서 하체 8점 중 6점 이상이 화면 안에 있고 가시성이 0.5 이상인 구간을 사용한다.

A+B는 좌우 15개 특징씩 복원해 점수를 계산한다. 각 구간에서 10개 모델의 예측을 평균하고, 구간별 좌우 점수를 같은 비중으로 평균한다. `analysis.gdi.windows`에 구간별 시각과 점수를, `analysis.gdi.value`에 영상의 좌우 평균값을 저장한다. 유효 구간이 없으면 점수는 비워 두고 재촬영을 안내한다. 무릎과 걸음은 종전 측면 구간을 쓴다. 예전 N8 점수는 그대로 표시하며 다른 모델 버전과 변화량을 계산하지 않는다.

한 방향으로 5~6초 이상 연속 보행을 촬영한다. 방향 전환과 일상 동작은 D를 통과할 수 있다. 정면·반측면·측면을 함께 지원하지만 촬영 방향에 따른 오차가 남아 있다.

## 합성 좌표로 연결 시험

위에서 설치한 Python 환경을 활성화하고 `ai-module` 폴더에서 다음 명령을 실행한다. 첫 명령은 한 구간의 합성 관절 좌표를 분석하고, 두 번째 명령은 합성 방문 기록을 비교한다.

```powershell
python cli.py fixtures/request-v2.json
python history_cli.py fixtures/history-synthetic.json
```

HTTP 연결을 시험할 때는 `python server.py --port 8877`로 로컬 서버를 시작한다. 같은 폴더에서 다른 터미널을 열고 `python client/backend_example.py fixtures/request-v2.json`을 실행한다. 방문 비교는 `python client/backend_example.py fixtures/history-synthetic.json --operation compare-history`로 확인한다. 분석 응답은 `ai-analysis/2`, 방문 비교 응답은 `ai-history-comparison/1` 형식이다.

2026년 11월 19일 버전을 재현할 때는 당시 서버와 합성 예제가 함께 들어 있는 [팀 연동 시험 ZIP](./ai-module-integration.zip)을 사용한다. 현재 배포판 검증에는 위 명령과 현재 소스 파일을 사용한다.
