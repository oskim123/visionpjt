from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from model import (
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    DataValidationError,
    predict_rows,
    train_model,
    validate_training_data,
    validate_prediction_data,
)


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
TRAINING_FILE = DATA_DIR / "설비_학습용.csv"
PREDICTION_FILE = DATA_DIR / "설비_새데이터_예측용.csv"

st.set_page_config(page_title="설비 고장 분류 앱", page_icon="⚙️", layout="wide")
st.title("⚙️ 설비 고장 분류 앱")
st.caption("고장 여부를 분류하는 참고 도구입니다. 설비 자동 조치나 고장까지 남은 시간 예측은 하지 않습니다.")


def _read_csv(raw: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(BytesIO(raw), encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            return pd.read_csv(BytesIO(raw), encoding="cp949")
        except (UnicodeDecodeError, pd.errors.ParserError) as error:
            raise DataValidationError(f"CSV를 읽을 수 없습니다: {error}") from error
    except pd.errors.ParserError as error:
        raise DataValidationError(f"CSV 형식을 확인해 주세요: {error}") from error


def _clear_session_values(*keys: str) -> None:
    for key in keys:
        st.session_state.pop(key, None)


def _metric_values(metrics: dict[str, float]) -> None:
    columns = st.columns(4)
    for column, label, key in zip(
        columns,
        ("정확도", "고장 재현율", "고장 정밀도", "F1"),
        ("accuracy", "recall", "precision", "f1"),
    ):
        column.metric(label, f"{metrics[key]:.1%}")


st.header("1. 학습 데이터 확인")
training_upload = st.file_uploader(
    "학습 CSV 선택 (선택사항, 미선택 시 앱의 기본 파일 사용)",
    type="csv",
    key="training_upload",
)
try:
    training_bytes = (
        training_upload.getvalue()
        if training_upload is not None
        else TRAINING_FILE.read_bytes()
    )
except OSError as error:
    st.error(f"기본 학습 CSV를 찾거나 읽을 수 없습니다: {error}")
    st.stop()

training_fingerprint = sha256(training_bytes).hexdigest()
if st.session_state.get("training_fingerprint") != training_fingerprint:
    _clear_session_values("training_result", "manual_result", "batch_result")
    st.session_state["training_fingerprint"] = training_fingerprint

try:
    training_data = _read_csv(training_bytes)
    _, training_labels = validate_training_data(training_data)
except (DataValidationError, OSError) as error:
    st.error(f"학습 데이터를 확인해 주세요. {error}")
    st.stop()

st.dataframe(training_data, width="stretch", height=300)
counts = training_labels.value_counts().reindex([0, 1], fill_value=0)
count_columns = st.columns(2)
count_columns[0].metric("정상 (0)", f"{counts[0]:,}건")
count_columns[1].metric("고장 (1)", f"{counts[1]:,}건")

st.header("2. 모델 학습 및 별도 평가")
if st.button("모델 학습하기", type="primary"):
    try:
        st.session_state["training_result"] = train_model(training_data)
        _clear_session_values("manual_result", "batch_result")
    except (DataValidationError, ValueError) as error:
        st.error(f"모델을 학습하지 못했습니다: {error}")

training_result = st.session_state.get("training_result")
if training_result is None:
    st.info("예측하려면 먼저 ‘모델 학습하기’를 누르세요.")
else:
    st.write(
        f"층화 분할: 학습 {training_result.train_rows:,}건, "
        f"평가 {training_result.test_rows:,}건 (random_state=42)"
    )
    st.subheader("평가 자료 성능")
    _metric_values(training_result.metrics)
    confusion_table = pd.DataFrame(
        training_result.confusion,
        index=["실제 정상", "실제 고장"],
        columns=["정상 예측", "고장 예측"],
    )
    st.caption("혼동표")
    st.dataframe(confusion_table, width="stretch")
    missed = int(training_result.confusion[1, 0])
    false_alarms = int(training_result.confusion[0, 1])
    st.write(f"놓친 고장: **{missed}건** · 정상인데 고장으로 본 오경보: **{false_alarms}건**")

    st.subheader("전부 정상으로 예측하는 기준과 비교")
    _metric_values(training_result.baseline_metrics)
    baseline_missed = int(training_result.baseline_confusion[1, 0])
    baseline_false_alarms = int(training_result.baseline_confusion[0, 1])
    st.write(
        f"기준 모델은 놓친 고장 **{baseline_missed}건**, 오경보 **{baseline_false_alarms}건**입니다. "
        "고장 재현율은 실제 고장 중 찾아낸 비율이고, 정밀도는 고장 예측 중 실제 고장인 비율입니다."
    )

st.header("3. 조건을 직접 입력해 예측")
has_model = training_result is not None
with st.form("manual_prediction"):
    category = st.selectbox("제품유형", ("L", "M", "H"))
    columns = st.columns(2)
    manual_values = {}
    defaults = {
        "대기온도_K": 300.0,
        "공정온도_K": 310.0,
        "회전속도_rpm": 1500.0,
        "토크_Nm": 40.0,
        "공구사용시간_min": 100.0,
    }
    for index, field in enumerate(NUMERIC_COLUMNS):
        manual_values[field] = columns[index % 2].number_input(
            field, value=defaults[field], format="%.2f", key=f"manual_{field}"
        )
    manual_submit = st.form_submit_button("입력 조건 예측", disabled=not has_model)
if manual_submit and has_model:
    manual_data = pd.DataFrame([{"제품유형": category, **manual_values}])
    st.session_state["manual_result"] = predict_rows(
        training_result.model, manual_data, training_result.feature_ranges
    )
if st.session_state.get("manual_result") is not None:
    st.dataframe(st.session_state["manual_result"], width="stretch")
    score = float(st.session_state["manual_result"]["고장 클래스 모델 점수"].iloc[0])
    st.caption(f"고장 클래스 모델 점수: {score:.1%} (검증된 실제 고장 확률이 아닙니다)")
    st.bar_chart(
        st.session_state["manual_result"].set_index(ID_COLUMN)[["고장 클래스 모델 점수"]]
    )

st.header("4. 새 CSV 일괄 예측")
prediction_upload = st.file_uploader(
    "예측할 정답 없는 CSV 선택 (미선택 시 기본 예측 샘플 사용)",
    type="csv",
    key="prediction_upload",
)
try:
    prediction_bytes = (
        prediction_upload.getvalue()
        if prediction_upload is not None
        else PREDICTION_FILE.read_bytes()
    )
except OSError as error:
    st.error(f"기본 예측 CSV를 찾거나 읽을 수 없습니다: {error}")
    st.stop()

prediction_fingerprint = sha256(prediction_bytes).hexdigest()
if st.session_state.get("prediction_fingerprint") != prediction_fingerprint:
    _clear_session_values("batch_result")
    st.session_state["prediction_fingerprint"] = prediction_fingerprint

try:
    prediction_data = _read_csv(prediction_bytes)
    validate_prediction_data(prediction_data)
except (DataValidationError, OSError) as error:
    st.error(f"예측 데이터를 확인해 주세요. {error}")
    st.stop()

preview_columns = [column for column in (ID_COLUMN, *FEATURE_COLUMNS) if column in prediction_data]
st.caption(f"예측 입력 미리보기 · {len(prediction_data):,}건")
st.dataframe(prediction_data.loc[:, preview_columns], width="stretch", height=220)
if st.button("새 자료 예측 실행", disabled=not has_model):
    try:
        st.session_state["batch_result"] = predict_rows(
            training_result.model, prediction_data, training_result.feature_ranges
        )
    except DataValidationError as error:
        st.error(f"예측하지 못했습니다. {error}")

batch_result = st.session_state.get("batch_result")
if batch_result is not None:
    st.subheader("예측 결과")
    st.dataframe(batch_result, width="stretch", height=320)
    outcome_counts = (
        batch_result["분류 결과"].value_counts().rename_axis("분류 결과").to_frame("건수")
    )
    st.bar_chart(outcome_counts)
    st.bar_chart(batch_result.set_index(ID_COLUMN)[["고장 클래스 모델 점수"]])
    range_count = int((batch_result["학습 범위 이탈"] == "예").sum())
    st.caption(
        f"학습 범위를 벗어난 입력: {range_count}건. 범위 이탈은 학습 자료의 훈련 분할에서 "
        "관측한 숫자 범위와 비교한 경고이며, 그 자체로 예측 오류를 뜻하지 않습니다."
    )
    csv_bytes = batch_result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "예측 결과 CSV 다운로드",
        data=csv_bytes,
        file_name="설비_고장분류_예측결과.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "모델 점수는 의사결정나무의 고장 클래스 점수이며 보정·검증된 실제 고장 확률이 아닙니다. "
    "예측 결과만으로 설비를 자동 제어하거나 정비를 결정하지 마세요."
)
