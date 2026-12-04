# 작업 현황

- 최종 갱신: 2026-12-04
- 단계: 모델·앱 로컬 실행 검증 완료; 실제 외부 API·실기기·배포 검증 전

## 실제 데이터 점검과 모델

- `data/KolektorSDD`의 50개 `kosXX` 그룹에서 JPG/마스크 399쌍을 재검증했다. 마스크 원본 픽셀 기준 정상 347장, 불량 52장이다. 누락·중복 쌍과 크기 불일치가 없었다.
- `train_model.py`는 `labels.csv` 생성, 그룹 분할, scaler와 분류기 학습, validation threshold 선택, test 평가 및 보고서 저장을 수행한다.
- seed 42 그룹 분할: train 279장/35그룹(정상 243, 불량 36), validation 56장/7그룹(정상 48, 불량 8), test 64장/8그룹(정상 56, 불량 8). 실제 manifest에서 그룹 교집합이 없고 전체 50개 그룹이 한 번씩 배정됐다.
- `StandardScaler`와 `LogisticRegression(class_weight="balanced")`는 train만 fit했다. validation에서 선택한 threshold는 `6.03945976`이다.
- test 실제 예측: accuracy 0.9375, defect precision 0.8333, defect recall 0.6250, confusion matrix `[[55, 1], [3, 5]]`; 오분류 4건의 경로와 유형을 CSV에 기록했다.
- 점수는 LogisticRegression `decision_function` margin이며 정확도나 보정된 실제 불량 확률이 아니다.
- 활성 모델은 `models/kolektor_logistic_hog.joblib`; 이전 `models/defect_classifier.joblib`은 기존 파일로 보존했고 새 앱은 사용하지 않는다.

## 앱 구현 및 검증

- FastAPI와 HTML/CSS/JavaScript 화면에 이미지 업로드/실제 모델 추론, 정답별 고정 test 샘플, `getUserMedia` 카메라, 연습 초안, Gemini 프록시, 편집/검토 게이트, Word 다운로드 기능을 구현했다.
- 새 서버는 `http://127.0.0.1:8000`에서 실행 중이다. health와 model-info 응답 성공, HTML/static 응답 성공, 모델의 샘플·업로드 추론을 확인했다.
- 정상 test 샘플은 정상으로, 불량 test 샘플은 **정상으로 오분류**됐다. 불량 샘플은 예측 결과와 무관하게 사전 선정·표시됐으며 오분류 CSV에도 포함돼 있다.
- 브라우저에서 시험 샘플 → 연습 초안 → 본문 수정 → 검토 완료 → Word 다운로드를 확인했다. 375px viewport에서 문서 가로 overflow가 없었다.
- Gemini 버튼이 검사 전에는 비활성화돼 멈춘 것처럼 보이던 문제를 수정했다. 이제 누르면 이미지 검사를 먼저 하라는 안내가 표시되고, 검사 전에는 API 요청을 보내지 않는다.
- 모의 브라우저 MediaStream에서 닫기와 pagehide 시 track 상태가 `ended`, video 연결 해제, Gemini 키 입력값 제거를 확인했다. 실제 PC/스마트폰 카메라 장치는 테스트하지 않았다.
- Gemini 요청은 모의 전송으로 검사했다. 요청 텍스트 allowlist와 429 오류 시 성공 초안으로 대체하지 않는 동작을 확인했다. 실제 키나 live API 호출은 사용하지 않았다.
- unittest 9개 통과. 데이터/학습/scaler 분할, API 업로드와 샘플, Gemini 모의 payload·키 없음·실패, Word 검토 전 차단/다운로드를 포함한다.
- Pylance workspace 진단 오류/경고 없음, Python compile과 `pip check` 통과.
- Python 3.13 `.venv`에 의존성을 설치하고 버전을 `requirements.txt`에 고정했다. 실행 명령은 [README.md](./README.md)에 정리했다.
- `.gitignore`는 전체 데이터, label/split/report 산출물, 비밀/임시 파일과 legacy 모델을 제외하고 새 모델과 사전 선정된 두 test 예시만 허용한다.
- 이전 Streamlit 프로토타입 서버(8501)는 새 서버 health 확인 후 종료했다.

## 아직 하지 않은 검증

- 브라우저 모의 track 테스트는 했으나 실제 카메라 하드웨어, 권한 허용/거부, 스마트폰 HTTPS 경로는 검증하지 않았다.
- Gemini 실제 API 호출, 사용자의 실제 키 수명/외부 요청은 검증하지 않았다.
- GitHub 업로드와 Vercel 배포/배포물 전체 데이터 누락 확인은 하지 않았다. 이 작업공간에는 Git 메타데이터가 없다.

## 외부 기준

- Gemini `gemini-3.5-flash-lite` 공식 모델 문서는 Stable, 표준 무료 티어 입력/출력 무료로 표시한다. 무료 티어 텍스트가 Google 제품 개선에 사용될 수 있어 UI 동의를 요구한다. 무료 한도와 모델 권한은 변동될 수 있다.
- 공식 Vercel FastAPI 문서는 `app.py` entrypoint와 Python 3.13을 지원 대상으로 설명한다. 프로젝트 실제 배포는 검증하지 않았다.
