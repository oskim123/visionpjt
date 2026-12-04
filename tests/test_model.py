import unittest

import pandas as pd

from model import (
    DataValidationError,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    predict_rows,
    train_model,
    validate_prediction_data,
    validate_training_data,
)


def make_training_data() -> pd.DataFrame:
    rows = []
    for index in range(100):
        rows.append(
            {
                "사례ID": f"TR-{index:04d}",
                "제품유형": ("L", "M", "H")[index % 3],
                "대기온도_K": 296 + index / 100,
                "공정온도_K": 306 + index / 100,
                "회전속도_rpm": 1200 + index,
                "토크_Nm": 20 + index / 10,
                "공구사용시간_min": index,
                "고장여부": int(index % 4 == 0),
            }
        )
    return pd.DataFrame(rows)


class ModelTests(unittest.TestCase):
    def test_training_uses_only_six_inputs_and_stratified_split(self):
        source = make_training_data()
        result = train_model(source)

        self.assertEqual(list(FEATURE_COLUMNS), ["제품유형", *NUMERIC_COLUMNS])
        self.assertEqual((result.train_rows, result.test_rows), (80, 20))
        self.assertEqual(result.confusion.shape, (2, 2))
        self.assertEqual(result.baseline_metrics["recall"], 0.0)
        self.assertEqual(result.model.named_steps["classifier"].max_depth, 4)
        self.assertEqual(result.model.named_steps["classifier"].min_samples_leaf, 20)
        self.assertNotIn("사례ID", result.model.named_steps["preprocessor"].feature_names_in_)

    def test_invalid_training_values_are_reported(self):
        source = make_training_data()
        source["토크_Nm"] = source["토크_Nm"].astype(object)
        source.loc[0, "토크_Nm"] = "숫자오류"
        with self.assertRaisesRegex(DataValidationError, "잘못된 숫자"):
            validate_training_data(source)

        source = make_training_data()
        source.loc[0, "제품유형"] = "X"
        with self.assertRaisesRegex(DataValidationError, "제품유형"):
            validate_training_data(source)

        source = make_training_data().drop(columns=["토크_Nm"])
        with self.assertRaisesRegex(DataValidationError, "필수 열"):
            validate_training_data(source)

    def test_prediction_rejects_labels_and_marks_out_of_range(self):
        result = train_model(make_training_data())
        prediction = pd.DataFrame(
            [
                {
                    "사례ID": "NEW-1",
                    "제품유형": "L",
                    "대기온도_K": 999,
                    "공정온도_K": 310,
                    "회전속도_rpm": 1500,
                    "토크_Nm": 40,
                    "공구사용시간_min": 100,
                }
            ]
        )
        output = predict_rows(result.model, prediction, result.feature_ranges)
        self.assertEqual(output.loc[0, "학습 범위 이탈"], "예")
        self.assertIn("대기온도_K", output.loc[0, "범위 이탈 항목"])

        with self.assertRaisesRegex(DataValidationError, "정답 열"):
            validate_prediction_data(prediction.assign(고장여부=1))

        prediction["토크_Nm"] = prediction["토크_Nm"].astype(object)
        prediction.loc[0, "토크_Nm"] = ""
        with self.assertRaisesRegex(DataValidationError, "빈 값"):
            validate_prediction_data(prediction)


if __name__ == "__main__":
    unittest.main()
