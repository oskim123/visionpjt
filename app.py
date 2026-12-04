from io import BytesIO

import joblib
import streamlit as st
from PIL import Image, UnidentifiedImageError

from model import DEFAULT_DECISION_THRESHOLD, DEFAULT_MODEL_PATH, predict_image

st.set_page_config(page_title="불량 이미지 판정", page_icon="🔎", layout="wide")

st.title("이미지 품질 검사")
st.caption("학습된 이미지 분류 모델을 사용해 제품 이미지를 정상 또는 불량으로 판정합니다.")

if not DEFAULT_MODEL_PATH.is_file():
    st.error("학습된 모델을 찾을 수 없습니다. 먼저 `python train_model.py`를 실행해 주세요.")
    st.stop()

try:
    bundle = joblib.load(DEFAULT_MODEL_PATH)
except (OSError, EOFError, ValueError, KeyError) as error:
    st.error(f"모델을 불러오지 못했습니다: {error}")
    st.stop()

metadata = bundle["metadata"]
validation = metadata["validation"]

metric_columns = st.columns(4)
metric_columns[0].metric("학습 이미지", f"{metadata['image_count']:,}장")
metric_columns[1].metric("정상 / 불량", f"{metadata['normal_count']} / {metadata['defect_count']}")
metric_columns[2].metric("검증 균형 정확도", f"{validation['balanced_accuracy']:.1%}")
metric_columns[3].metric("불량 재현율", f"{validation['defect_recall']:.1%}")

threshold = st.sidebar.slider(
    "불량 판정 민감도",
    min_value=0.05,
    max_value=0.95,
    value=float(metadata.get("decision_threshold", DEFAULT_DECISION_THRESHOLD)),
    step=0.05,
    help="기준을 낮추면 더 많은 이미지를 불량 의심으로 표시하며, 오탐이 늘 수 있습니다.",
)
st.sidebar.caption(f"현재 불량 판정 기준: {threshold:.0%}")

st.divider()
uploaded_file = st.file_uploader(
    "검사할 제품 이미지를 업로드하세요",
    type=["jpg", "jpeg", "png", "bmp"],
    help="한 번에 한 장씩 판정합니다.",
)

if uploaded_file is not None:
    try:
        image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"이미지를 읽을 수 없습니다: {error}")
        st.stop()

    label, defect_probability = predict_image(bundle, image, threshold)
    image_column, result_column = st.columns([1.2, 1])
    with image_column:
        st.image(image, caption=uploaded_file.name, use_container_width=True)
    with result_column:
        if label:
            st.error("판정 결과: 불량 의심")
        else:
            st.success("판정 결과: 정상")
        st.metric("불량 가능성", f"{defect_probability:.1%}")
        st.progress(defect_probability)
        st.caption(
            "모델 출력 확률은 학습 데이터 기준의 참고값입니다. "
            "실제 품질 판정에 적용하기 전 현장 데이터로 성능을 검증하세요."
        )
else:
    st.info("이미지를 업로드하면 판정 결과와 불량 가능성을 확인할 수 있습니다.")

with st.expander("모델 및 검증 정보"):
    st.write(f"모델 버전: {metadata['model_version']}")
    st.write(
        f"검증 데이터: {validation['validation_images']}장, "
        f"{validation['validation_groups']}개 촬영 그룹 분리"
    )
    st.write(f"검증 지표 판정 기준: {validation['decision_threshold']:.0%}")
    st.write(f"불량 정밀도: {validation['defect_precision']:.1%}")
    st.write(f"검증 균형 정확도: {validation['balanced_accuracy']:.1%}")
