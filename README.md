# 금속 표면 이미지 검사 대시보드

KolektorSDD의 JPG와 대응 `_label.bmp` 마스크를 이용해 정상(0)/불량(1) 분류 모델을 CPU로 학습하고, FastAPI + HTML/CSS/JavaScript 웹앱에서 이미지를 검사합니다. 마스크는 학습용 라벨 생성에만 사용하며 추론 입력에는 사용하지 않습니다.

이 모델은 작은 금속 표면 데이터셋을 이용한 **교육용 기준 모델**입니다. 임의 제품의 품질을 보증하거나 자동 승인하지 않습니다.

## 환경 설정

Windows 11 PowerShell과 Python 3.13에서:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PowerShell 실행 정책 때문에 활성화가 막히면 가상환경의 Python을 직접 실행해도 됩니다.

## 학습 및 평가

아래 명령은 데이터 쌍을 다시 검사하고 `labels.csv`를 재생성한 뒤 그룹 분할, CPU 학습, validation threshold 선택, held-out test 평가까지 실행합니다.

```powershell
.\.venv\Scripts\python.exe train_model.py
```

기본 데이터 위치는 `data\KolektorSDD`입니다. 학습 산출물은 로컬에서 생성되며 `.gitignore`로 데이터 전체와 평가 자료는 제외됩니다.

- `labels.csv`: 이미지/마스크 상대 경로, 정답 라벨, 그룹
- `artifacts\split_manifest.csv`: seed 42의 train/validation/test 이미지 분할
- `models\kolektor_logistic_hog.joblib`: 학습된 scaler와 LogisticRegression 모델, 모델 메타데이터
- `models\preprocessing.json`: `hog-brightness-v1` 전처리 규격
- `reports\evaluation.json`, `reports\evaluation.md`: threshold, test 지표, 혼동행렬
- `reports\misclassified_cases.csv`: 실제 test 오분류 경로와 유형
- `examples\test_samples.json` 및 두 JPG: 정답 클래스와 정렬 경로로 사전 고정된 test 예시

최근 재검증 결과는 JPG/마스크 399쌍(정상 347, 불량 52), 50개 그룹입니다. seed 42 그룹 분할은 train 279장/35그룹, validation 56장/7그룹, test 64장/8그룹이며 그룹 중복이 없습니다. test에서 정확도 93.75%, 불량 정밀도 83.33%, 불량 재현율 62.50%, 혼동행렬 `[[55, 1], [3, 5]]`를 기록했습니다. threshold는 validation에서만 선택했습니다. 표본이 작으므로 실제 생산 성능을 보장하지 않습니다.

화면의 모델 점수는 LogisticRegression `decision_function` margin이며 정확도 또는 보정된 실제 불량 확률이 아닙니다.

## 웹앱 실행 (학습과 별도)

먼저 위 학습이 완료되어 새 모델 파일이 있어야 합니다. 서버 실행:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다. 상태 확인은 `http://127.0.0.1:8000/api/health`입니다. 서버를 종료하려면 실행 중인 PowerShell에서 `Ctrl+C`를 누릅니다.

웹캠은 `getUserMedia`를 사용하고 닫기/전환/페이지 종료 시 트랙을 중지합니다. 브라우저 권한과 HTTPS 또는 localhost가 필요합니다. 실제 기기 카메라 검증은 아직 완료되지 않았습니다.

## 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

현재 테스트는 데이터 라벨·그룹 격리·train 전용 scaler fit·FastAPI 업로드/샘플·Gemini 모의 요청의 텍스트 allowlist와 실패 처리·Word 검토 게이트를 확인합니다. 실제 Gemini API 호출과 실제 카메라 장치 테스트는 수행하지 않았습니다.

## Gemini 초안 및 데이터 취급

Gemini 기능은 선택 사항입니다. UI에 사용자가 키를 입력하고, 입력 동안 브라우저 메모리에서만 유지되며 지우기 버튼과 페이지 이탈 시 제거됩니다. 서버는 키를 인증 헤더로만 사용하고 저장하지 않습니다. 외부 요청 본문에는 검사 결과, 모델 점수/threshold/버전, 사용자가 입력한 제품명/메모만 포함하며 이미지, 마스크, 파일 경로, test 정답은 보내지 않습니다. 점수는 확률이 아닙니다.

현재 후보 모델 `gemini-3.5-flash-lite`는 공식 문서에서 Stable로 표시되고 표준 무료 티어 입력/출력 비용은 무료입니다. 무료 요청 내용은 Google 제품 개선에 사용될 수 있습니다. 회사 승인 없이 기밀 정보나 개인정보를 보내지 마세요. 요청 한도, 모델 접근 권한, 데이터 정책은 바뀔 수 있으므로 사용 전에 공식 문서를 다시 확인하세요. Gemini API 연동은 모의 테스트만 통과했으며 live 호출은 확인하지 않았습니다.

키가 없어도 연습 템플릿을 만들 수 있으며 실제 AI 초안과 구분됩니다. Gemini 요청 실패는 오류로 표시하고 템플릿으로 대체하지 않습니다. Word 다운로드는 사용자가 초안을 수정·검토 완료한 뒤에만 허용됩니다.

Gemini 버튼은 검사 전에도 눌러 진행 방법을 확인할 수 있습니다. 실제 요청에는 이미지 검사 완료, 사용자 API 키 입력, 무료 티어 데이터 안내 확인이 필요합니다.

## 배포 참고

Vercel 공식 문서는 저장소 루트의 `app.py` FastAPI 인스턴스, `requirements.txt`, `.python-version`을 지원합니다. `.python-version`은 Python 3.13으로 설정되어 있습니다. 저장소에 코드를 올릴 때는 `data\`, `labels.csv`, `artifacts\`, `reports\`, 비밀정보를 포함하지 말고, 학습된 새 모델과 사전 선정된 두 샘플만 포함됐는지 확인하세요. Vercel 배포 및 HTTPS 카메라, 업로드 한도, 실제 Gemini 요청은 이 프로젝트에서 아직 검증하지 않았습니다.

- [Gemini 모델/가격](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
- [Gemini API 가격/무료 티어 및 데이터 사용](https://ai.google.dev/gemini-api/docs/pricing)
- [Gemini `generateContent` API](https://ai.google.dev/api/generate-content)
- [Vercel FastAPI 배포](https://vercel.com/docs/frameworks/backend/fastapi)
- [Vercel Python 버전 설정](https://vercel.com/docs/functions/runtimes/python/python-version)
