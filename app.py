from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Literal

import httpx
import joblib
from docx import Document
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from model import predict_image
from preprocessing import PREPROCESSING_VERSION
from train_model import MODEL_PATH, PROJECT_ROOT

STATIC_DIR = PROJECT_ROOT / "static"
SAMPLES_DIR = PROJECT_ROOT / "examples"
SAMPLES_MANIFEST = SAMPLES_DIR / "test_samples.json"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)


class InspectionPayload(BaseModel):
    predicted_label: Literal[0, 1]
    model_score: float = Field(allow_inf_nan=False)
    decision_threshold: float = Field(allow_inf_nan=False)
    model_version: str = Field(min_length=1, max_length=80)
    product_name: str = Field(default="", max_length=120)
    memo: str = Field(default="", max_length=1000)


class WordReportPayload(BaseModel):
    inspection: InspectionPayload
    draft: str = Field(min_length=1, max_length=12000)
    source: Literal["exercise", "gemini"]
    review_complete: bool


def _label_text(label: int) -> str:
    return "불량 의심" if label == 1 else "정상"


def _prediction_response(bundle: dict, image: Image.Image) -> dict:
    try:
        predicted_label, score = predict_image(bundle, image)
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(
            status_code=503, detail="저장 모델과 전처리 규격을 확인할 수 없습니다."
        ) from error
    metadata = bundle["metadata"]
    return {
        "predicted_label": predicted_label,
        "label_text": _label_text(predicted_label),
        "model_score": score,
        "score_type": "LogisticRegression decision_function margin (not a probability)",
        "decision_threshold": float(metadata["decision_threshold"]),
        "model_version": metadata["model_version"],
        "preprocessing_version": metadata["preprocessing_version"],
    }


def _load_sample_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"Invalid test sample manifest: {path}")
    required = {"id", "display_name", "expected_label", "file_name"}
    for sample in samples:
        if not isinstance(sample, dict) or not required.issubset(sample):
            raise ValueError(f"Invalid entry in test sample manifest: {path}")
        if sample["expected_label"] not in (0, 1):
            raise ValueError(f"Invalid sample label in manifest: {path}")
        if Path(sample["file_name"]).name != sample["file_name"]:
            raise ValueError(f"Unsafe sample filename in manifest: {path}")
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError(f"Duplicate sample IDs in manifest: {path}")
    return samples


def _exercise_draft(inspection: InspectionPayload) -> str:
    product = inspection.product_name.strip() or "미입력"
    memo = inspection.memo.strip() or "미입력"
    return "\n".join(
        [
            "연습용 템플릿(생성형 AI 미사용)",
            "",
            f"제품명: {product}",
            f"검사 결과: {_label_text(inspection.predicted_label)}",
            f"모델 출력 점수: {inspection.model_score:.6f}",
            f"판정 기준 점수: {inspection.decision_threshold:.6f}",
            f"모델 버전: {inspection.model_version}",
            f"메모: {memo}",
            "",
            "검토 메모: 현장 검사 기준과 원본을 확인한 뒤 필요한 내용을 직접 수정하세요.",
            "주의: 이 결과는 금속 표면 교육용 기준 모델의 출력이며 품질 보증이 아닙니다.",
        ]
    )


def _gemini_text(inspection: InspectionPayload) -> str:
    if not math.isfinite(inspection.model_score) or not math.isfinite(
        inspection.decision_threshold
    ):
        raise HTTPException(status_code=422, detail="검사 점수가 올바르지 않습니다.")
    allowlisted_data = {
        "inspection_result": _label_text(inspection.predicted_label),
        "model_score": inspection.model_score,
        "decision_threshold": inspection.decision_threshold,
        "model_score_is_probability": False,
        "model_version": inspection.model_version,
        "product_name": inspection.product_name.strip(),
        "memo": inspection.memo.strip(),
    }
    return json.dumps(allowlisted_data, ensure_ascii=False)


def _docx_response(payload: WordReportPayload) -> StreamingResponse:
    if not payload.review_complete:
        raise HTTPException(
            status_code=409, detail="초안을 수정하고 검토 완료를 확인한 뒤 다운로드하세요."
        )
    inspection = payload.inspection
    if not math.isfinite(inspection.model_score) or not math.isfinite(
        inspection.decision_threshold
    ):
        raise HTTPException(status_code=422, detail="검사 점수가 올바르지 않습니다.")

    document = Document()
    document.add_heading("이미지 검사 보고서", 0)
    document.add_paragraph(
        "교육용 기준 모델 보고서 — 임의 제품의 품질을 보증하지 않습니다."
    )
    document.add_heading("검사 정보", level=1)
    document.add_paragraph(f"작성 시각(UTC): {datetime.now(timezone.utc).isoformat()}")
    document.add_paragraph(f"제품명: {inspection.product_name.strip() or '미입력'}")
    document.add_paragraph(f"검사 결과: {_label_text(inspection.predicted_label)}")
    document.add_paragraph(f"모델 출력 점수: {inspection.model_score:.6f}")
    document.add_paragraph(f"판정 기준 점수: {inspection.decision_threshold:.6f}")
    document.add_paragraph(f"모델 버전: {inspection.model_version}")
    document.add_paragraph(f"메모: {inspection.memo.strip() or '미입력'}")
    document.add_paragraph(
        "점수는 LogisticRegression decision_function 출력이며 정확도나 "
        "보정된 실제 불량 확률이 아닙니다."
    )
    document.add_heading("검토한 보고서 초안", level=1)
    for line in payload.draft.splitlines():
        document.add_paragraph(line)
    if payload.source == "gemini":
        document.add_paragraph("생성형 AI 사용: 예 (Gemini 초안, 사람 검토 완료)")
    else:
        document.add_paragraph("생성형 AI 사용: 아니오 (연습용 템플릿, 사람 검토 완료)")
    document.add_paragraph(
        "이 문서는 교육 목적으로 제공됩니다. 실제 품질 판정과 승인에는 "
        "조직의 검사 기준 및 담당자의 확인이 필요합니다."
    )

    output = BytesIO()
    document.save(output)
    output.seek(0)
    return StreamingResponse(
        output,
        media_type=(
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        ),
        headers={
            "Content-Disposition": 'attachment; filename="inspection_report.docx"',
            "Cache-Control": "no-store",
        },
    )


def create_app(
    model_path: Path = MODEL_PATH,
    sample_manifest_path: Path = SAMPLES_MANIFEST,
    samples_dir: Path = SAMPLES_DIR,
    gemini_transport=None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.model_bundle = None
        if model_path.is_file():
            bundle = joblib.load(model_path)
            metadata = bundle.get("metadata", {})
            if metadata.get("preprocessing_version") != PREPROCESSING_VERSION:
                raise RuntimeError(
                    "Model/preprocessing version mismatch. Retrain the model."
                )
            application.state.model_bundle = bundle
        application.state.samples = _load_sample_manifest(sample_manifest_path)
        yield
        application.state.model_bundle = None

    application = FastAPI(
        title="금속 표면 이미지 검사 교육 앱",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.gemini_transport = gemini_transport
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health")
    async def health():
        bundle = application.state.model_bundle
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail="학습 모델이 없습니다. 먼저 `python train_model.py`를 실행하세요.",
            )
        return {
            "status": "ok",
            "model_version": bundle["metadata"]["model_version"],
        }

    @application.get("/api/model-info")
    async def model_info():
        bundle = application.state.model_bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="학습 모델이 없습니다.")
        metadata = bundle["metadata"]
        return {
            "model_version": metadata["model_version"],
            "preprocessing_version": metadata["preprocessing_version"],
            "decision_threshold": metadata["decision_threshold"],
            "model_score_note": (
                "모델 점수는 LogisticRegression decision_function 출력이며 "
                "정확도나 보정된 실제 불량 확률이 아닙니다."
            ),
            "dataset": metadata["dataset"],
            "splits": metadata["splits"],
            "test_metrics": metadata["test_metrics"],
        }

    @application.get("/api/samples")
    async def list_samples():
        return {"samples": application.state.samples}

    @application.get("/api/samples/{sample_id}/image")
    async def sample_image(sample_id: str):
        sample = next(
            (
                item
                for item in application.state.samples
                if item["id"] == sample_id
            ),
            None,
        )
        if sample is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        path = (samples_dir / sample["file_name"]).resolve()
        try:
            path.relative_to(samples_dir.resolve())
        except ValueError as error:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.") from error
        if not path.is_file():
            raise HTTPException(status_code=404, detail="시험 샘플 파일이 없습니다.")
        return FileResponse(path, media_type="image/jpeg")

    @application.get("/api/samples/{sample_id}/inspect")
    async def inspect_sample(sample_id: str):
        bundle = application.state.model_bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="학습 모델이 없습니다.")
        sample = next(
            (
                item
                for item in application.state.samples
                if item["id"] == sample_id
            ),
            None,
        )
        if sample is None:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.")
        path = (samples_dir / sample["file_name"]).resolve()
        try:
            path.relative_to(samples_dir.resolve())
        except ValueError as error:
            raise HTTPException(status_code=404, detail="시험 샘플을 찾을 수 없습니다.") from error
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            raise HTTPException(status_code=422, detail="시험 샘플 이미지를 읽지 못했습니다.") from error
        return {
            "sample": sample,
            "image_url": f"/api/samples/{sample_id}/image",
            "prediction": _prediction_response(bundle, image),
        }

    @application.post("/api/predict")
    async def predict(file: UploadFile = File(...)):
        bundle = application.state.model_bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="학습 모델이 없습니다.")
        content = await file.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413, detail="이미지 크기는 10 MB 이하여야 합니다."
            )
        try:
            with Image.open(BytesIO(content)) as source:
                source.verify()
            with Image.open(BytesIO(content)) as source:
                image = source.convert("RGB")
                image.load()
        except (OSError, UnidentifiedImageError, ValueError) as error:
            raise HTTPException(
                status_code=400, detail="지원되는 JPG, PNG 또는 BMP 이미지를 선택하세요."
            ) from error
        result = _prediction_response(bundle, image)
        result["filename"] = Path(file.filename or "upload").name
        return result

    @application.post("/api/reports/exercise")
    async def exercise_report(inspection: InspectionPayload):
        return {
            "source": "exercise",
            "source_label": "연습용 템플릿(생성형 AI 미사용)",
            "draft": _exercise_draft(inspection),
        }

    @application.post("/api/reports/gemini")
    async def gemini_report(
        inspection: InspectionPayload,
        api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
    ):
        if not api_key or not api_key.strip():
            raise HTTPException(status_code=400, detail="Gemini API 키를 입력하세요.")
        request_body = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "한국어 검사 보고서 초안을 작성하라. 입력에 있는 판정과 "
                            "점수를 사실로 단정하거나 임의로 수정하지 말고, 점수는 "
                            "확률이 아니라고 설명하라. 품질 보증이나 자동 승인으로 "
                            "표현하지 말고 사람이 검토할 초안임을 밝혀라."
                        )
                    }
                ]
            },
            "contents": [{"parts": [{"text": _gemini_text(inspection)}]}],
            "generationConfig": {"maxOutputTokens": 1200},
        }
        try:
            async with httpx.AsyncClient(
                timeout=30.0, transport=application.state.gemini_transport
            ) as client:
                response = await client.post(
                    GEMINI_URL,
                    headers={
                        "x-goog-api-key": api_key.strip(),
                        "Content-Type": "application/json",
                    },
                    json=request_body,
                )
        except httpx.TimeoutException as error:
            raise HTTPException(
                status_code=504, detail="Gemini 요청 시간이 초과되었습니다. 다시 시도하세요."
            ) from error
        except httpx.RequestError as error:
            raise HTTPException(
                status_code=502, detail="Gemini API에 연결하지 못했습니다."
            ) from error

        if response.status_code in (401, 403):
            raise HTTPException(
                status_code=401, detail="Gemini API 키 또는 모델 접근 권한을 확인하세요."
            )
        if response.status_code == 429:
            raise HTTPException(
                status_code=429, detail="Gemini 사용 한도에 도달했습니다. 한도를 확인하세요."
            )
        if response.status_code < 200 or response.status_code >= 300:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API 요청이 실패했습니다 (HTTP {response.status_code}).",
            )
        try:
            payload = response.json()
            draft = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise HTTPException(
                status_code=502, detail="Gemini 응답에 보고서 초안이 없습니다."
            ) from error
        if not isinstance(draft, str) or not draft.strip():
            raise HTTPException(
                status_code=502, detail="Gemini 응답에 보고서 초안이 없습니다."
            )
        return {
            "source": "gemini",
            "source_label": "Gemini AI 초안(미검토)",
            "model": GEMINI_MODEL,
            "draft": draft.strip(),
        }

    @application.post("/api/reports/docx")
    async def download_docx(payload: WordReportPayload):
        return _docx_response(payload)

    return application


app = create_app()
