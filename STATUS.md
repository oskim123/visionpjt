# 작업 현황

- 최종 갱신: 2026-12-04
- 단계: 모델 학습 및 API/보고서 기능 구현 완료; 브라우저 실기기/실제 외부 API/배포 검증 진행 전

## 실제 데이터 점검과 모델

- `data/KolektorSDD`의 50개 `kosXX` 그룹에서 JPG/마스크 399쌍을 재검증했다. 마스크 규칙 기준 정상 347장, 불량 52장이다. 페어 누락, 중복 키, 이미지/마스크 크기 불일치가 없었다.
- `train_model.py`는 `labels.csv` 생성, 그룹 분할, scaler와 분류기 학습, validation threshold 선택, test 평가 및 보고서 저장을 수행한다.
- seed 42 그룹 분할: train 279장/35그룹(정상 243, 불량 36), validation 56장/7그룹(정상 48, 불량 8), test 64장/8그룹(정상 56, 불량 8). 실제 manifest에서 그룹 교집합은 없다.
- `StandardScaler`와 `LogisticRegression(class_weight="balanced")`는 train만 fit했다. validation에서 선택한 threshold는 `6.03945976`이다.
- test 실제 예측: accuracy 0.9375, defect precision 0.8333, defect recall 0.6250, confusion matrix `[[55, 1], [3, 5]]`; 오분류 4건의 경로와 유형을 CSV에 기록했다.
- 화면의 score는 LogisticRegression decision margin이며 정확도나 보정된 실제 불량 확률이 아니다.
- 활성 모델은 `models/kolektor_logistic_hog.joblib`; 이전 `models/defect_classifier.joblib`은 기존 파일로 보존했고 새 앱은 사용하지 않는다.

## 앱 구현 및 검증

- FastAPI와 HTML/CSS/JavaScript 화면에 이미지 업로드/실제 모델 추론, 정답별 고정 test 샘플, `getUserMedia` 카메라, 연습 초안, Gemini 프록시, 편집/검토 게이트, Word 다운로드 기능을 구현했다.
- Gemini 요청은 모의 전송으로 검사했다. 요청 텍스트 allowlist와 429 오류 시 성공 초안으로 대체하지 않는 동작을 확인했다. 키를 실제 외부 API에 보내는 테스트는 하지 않았다.
- unittest 8개가 통과했다. 데이터/학습/scaler 분할, API 업로드와 샘플, Gemini 모의 payload 및 실패, Word 검토 전 차단/다운로드를 포함한다.
- Pylance workspace 진단에서 오류는 없고 사용되지 않는 import 경고 3건을 정리했다. Python 모듈 compile 검사도 통과했다.
- `.venv`에 Python 3.13 의존성을 설치했다. 실행 명령은 [README.md](./README.md)에 정리했다.
- `.gitignore`는 전체 데이터, label/split/report 산출물, 비밀/임시 파일과 legacy 모델을 제외하고 새 모델과 사전 선정된 두 test 예시만 허용한다.

## 아직 하지 않은 검증

- 새 FastAPI 서버를 로컬에서 실행한 뒤 health, 화면, 저장된 실제 모델의 upload/sample 추론을 스모크 테스트하고 있다.
- 브라우저 화면 및 실제 카메라 장치/권한 허용·거부와 트랙 해제 확인은 수행하지 않았다.
- Gemini 실제 API 호출, 사용자 키 수명/브라우저 동작 확인은 하지 않았다. 모의 테스트에 실제 키를 사용하지 않았다.
- GitHub 업로드와 Vercel 배포/배포물 전체 데이터 누락 확인은 하지 않았다. 이 작업공간에는 Git 메타데이터가 없다.

## 남은 핵심 작업

- 로컬 FastAPI health, 정적 화면, 실제 모델 업로드와 두 샘플 inference를 확인하고 실행 서버를 유지한다.
- 브라우저 키 삭제/임시 상태, 카메라 트랙 lifecycle 및 반응형 레이아웃을 점검한다. 실기기 미검증은 그대로 명시한다.
- GitHub에 업로드하기 전 배포 파일 목록/ignore 상태를 확인하고, Vercel에서 Python 3.13과 정적 자산/모델 로딩을 실제 검증한다.

## 외부 기준

- Gemini `gemini-3.5-flash-lite` 공식 모델 문서는 Stable, 표준 무료 티어 입력/출력 무료로 표시한다. 무료 티어 텍스트가 Google 제품 개선에 사용될 수 있어 UI 동의를 요구한다. 무료 한도와 모델 권한은 변동될 수 있다.
- 공식 Vercel FastAPI 문서는 `app.py` entrypoint와 Python 3.13을 지원 대상으로 설명한다. 프로젝트 실제 배포는 검증하지 않았다.
