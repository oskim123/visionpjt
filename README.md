# 이미지 정상/불량 판정 대시보드

KolektorSDD 이미지와 `*_label.bmp` 결함 마스크를 이용해 이미지 단위 정상/불량 분류기를 학습하고, Streamlit 대시보드에서 업로드한 이미지를 판정합니다. 마스크에 0이 아닌 픽셀이 하나라도 있으면 해당 이미지의 학습 라벨을 불량으로 지정합니다.

## 실행

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

대시보드는 기본적으로 `data/KolektorSDD` 데이터셋과 `models/defect_classifier.joblib` 모델을 사용합니다. 데이터 또는 모델 경로를 변경하려면 학습 스크립트에 `--data-dir` 및 `--model-path`를 전달하세요.

모델은 촬영 그룹 단위로 분리한 홀드아웃 검증 지표를 함께 저장하며, 추론 모델은 전체 데이터로 다시 학습합니다. 대시보드의 불량 판정 기준은 기본 20%이며, 사이드바에서 조정할 수 있습니다. 기준을 낮추면 불량을 더 많이 찾아낼 수 있지만 정상 제품을 불량으로 판정하는 오탐도 늘 수 있습니다.

소규모 데이터 기반의 기준 모델이므로 검증 지표는 참고용입니다. 실제 생산 품질 판정에 적용하기 전에 해당 환경의 데이터로 별도 검증과 임계값 조정이 필요합니다.
