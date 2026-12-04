# 설비 고장 분류 앱

Windows 11과 Python 3.13에서 Streamlit으로 실행하는 초보자용 분류 앱입니다.

## 설치 및 실행

1. 이 폴더를 VS Code에서 열고 상단 메뉴 **터미널 → 새 터미널**을 엽니다.
2. 가상 환경을 만들고 활성화합니다.

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   PowerShell이 스크립트 실행을 차단하면 VS Code 터미널에 표시되는 안내에 따라 실행 정책을 확인하세요. 또는 명령 프롬프트 터미널에서 `.venv\Scripts\activate.bat`을 실행할 수 있습니다.

3. 필요한 패키지를 설치합니다.

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. 앱을 실행합니다.

   ```powershell
   python -m streamlit run app.py
   ```

   브라우저에서 열리는 주소를 방문합니다. 기본 학습·예측 CSV는 `data` 폴더에 있습니다. 다른 학습 CSV나 정답 없는 예측 CSV도 화면에서 선택할 수 있습니다.

## 사용 순서

학습 자료와 정상·고장 건수를 확인하고 **모델 학습하기**를 누릅니다. 별도 평가 결과와 전부 정상으로 예측하는 기준을 확인한 다음, 조건을 직접 입력하거나 정답 없는 CSV를 선택해 예측합니다. 일괄 예측은 CSV로 다운로드할 수 있습니다.

예측의 고장 클래스 점수는 실제 고장 확률로 검증된 값이 아닙니다. 학습 범위 이탈 표시는 참고 경고이며, 이 앱은 설비를 자동 조치하거나 고장까지 남은 시간을 계산하지 않습니다.
