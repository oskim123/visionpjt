import { releaseCamera } from "/static/camera.mjs";

const state = {
  currentFile: null,
  currentResult: null,
  previewUrl: null,
  stream: null,
  facingMode: "environment",
  samples: [],
  draftSource: null,
};

const byId = (id) => document.getElementById(id);
const imageInput = byId("image-input");
const imageArea = byId("image-area");
const imagePreview = byId("image-preview");
const cameraArea = byId("camera-area");
const cameraVideo = byId("camera-video");
const uploadButton = byId("upload-inspect");
const sampleSelect = byId("sample-select");
const sampleButton = byId("sample-button");
const productName = byId("product-name");
const productMemo = byId("product-memo");
const geminiKey = byId("gemini-key");
const geminiConsent = byId("gemini-consent");
const exerciseButton = byId("exercise-draft");
const geminiButton = byId("gemini-draft");
const draftEditor = byId("report-draft");
const reviewComplete = byId("review-complete");
const downloadButton = byId("download-docx");

function showError(message) {
  const error = byId("app-error");
  error.textContent = message;
  error.hidden = false;
}

function clearError() {
  const error = byId("app-error");
  error.textContent = "";
  error.hidden = true;
}

function clearReport() {
  state.currentResult = null;
  state.draftSource = null;
  exerciseButton.disabled = true;
  geminiButton.disabled = false;
  draftEditor.value = "";
  draftEditor.disabled = true;
  reviewComplete.checked = false;
  reviewComplete.disabled = true;
  downloadButton.disabled = true;
  byId("report-status").textContent = "";
  byId("result-panel").hidden = true;
  byId("result-empty").hidden = false;
  byId("sample-truth").hidden = true;
}

function inspectionPayload() {
  if (!state.currentResult) {
    throw new Error("먼저 이미지를 검사하세요.");
  }
  return {
    predicted_label: state.currentResult.predicted_label,
    model_score: state.currentResult.model_score,
    decision_threshold: state.currentResult.decision_threshold,
    model_version: state.currentResult.model_version,
    product_name: productName.value.trim(),
    memo: productMemo.value.trim(),
  };
}

function displayResult(result, imageUrl, caption, expectedLabel = null) {
  clearError();
  state.currentResult = result;
  state.currentFile = null;
  if (state.previewUrl && imageUrl !== state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
  imagePreview.src = imageUrl;
  byId("image-caption").textContent = caption;
  imageArea.hidden = false;
  byId("result-empty").hidden = true;
  byId("result-panel").hidden = false;
  const resultPanel = byId("result-panel");
  resultPanel.classList.toggle("is-defect", result.predicted_label === 1);
  resultPanel.classList.toggle("is-normal", result.predicted_label === 0);
  byId("result-label").textContent = result.label_text;
  byId("result-score").textContent = Number(result.model_score).toFixed(6);
  byId("threshold-text").textContent =
    `적용 기준 점수: ${Number(result.decision_threshold).toFixed(6)} · 점수가 기준 이상이면 불량 의심`;
  byId("result-version").textContent =
    `모델 ${result.model_version} · 전처리 ${result.preprocessing_version}`;
  const truth = byId("sample-truth");
  if (expectedLabel === 0 || expectedLabel === 1) {
    truth.textContent = `교육용 시험 샘플 정답: ${expectedLabel === 1 ? "불량" : "정상"} (예측 결과와 무관하게 사전 선정)`;
    truth.hidden = false;
  } else {
    truth.hidden = true;
  }
  exerciseButton.disabled = false;
  geminiButton.disabled = false;
  draftEditor.disabled = false;
  byId("inspection-status").textContent = "검사가 완료되었습니다. 보고서 초안을 만들 수 있습니다.";
  updateReviewControls();
}

function showUploadedPreview(file) {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = URL.createObjectURL(file);
  imagePreview.src = state.previewUrl;
  byId("image-caption").textContent = file.name;
  imageArea.hidden = false;
  clearReport();
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `요청에 실패했습니다 (${response.status}).`);
  }
  return payload;
}

async function inspectFile(file) {
  if (!file) {
    showError("검사할 이미지를 선택하세요.");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showError("이미지 크기는 10 MB 이하여야 합니다.");
    return;
  }
  clearError();
  clearReport();
  if (!state.previewUrl || state.currentFile !== file) {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
  }
  byId("inspection-status").textContent = "저장된 모델로 검사 중입니다…";
  uploadButton.disabled = true;
  sampleButton.disabled = true;
  try {
    const form = new FormData();
    form.append("file", file, file.name || "camera-capture.jpg");
    const result = await requestJson("/api/predict", { method: "POST", body: form });
    displayResult(result, state.previewUrl, file.name || "촬영 이미지");
  } catch (error) {
    byId("inspection-status").textContent = "";
    showError(error.message);
  } finally {
    uploadButton.disabled = !state.currentFile;
    sampleButton.disabled = !sampleSelect.value;
  }
}

async function loadSample() {
  if (!sampleSelect.value) {
    return;
  }
  stopCamera();
  clearError();
  clearReport();
  sampleButton.disabled = true;
  byId("inspection-status").textContent = "고정된 시험 샘플을 모델로 검사 중입니다…";
  try {
    const sampleId = encodeURIComponent(sampleSelect.value);
    const data = await requestJson(`/api/samples/${sampleId}/inspect`);
    const imageUrl = `${data.image_url}?v=${encodeURIComponent(data.sample.id)}`;
    displayResult(
      data.prediction,
      imageUrl,
      data.sample.display_name,
      data.sample.expected_label,
    );
  } catch (error) {
    byId("inspection-status").textContent = "";
    showError(error.message);
  } finally {
    sampleButton.disabled = !sampleSelect.value;
  }
}

function stopCamera() {
  releaseCamera(state.stream, cameraVideo);
  state.stream = null;
  cameraArea.hidden = true;
  byId("camera-open").hidden = false;
  byId("camera-close").hidden = true;
  byId("camera-switch").disabled = true;
  byId("camera-capture").disabled = true;
}

async function openCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    byId("camera-status").textContent = "이 브라우저에서 카메라를 사용할 수 없습니다. 사진 업로드를 이용하세요.";
    return;
  }
  stopCamera();
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: state.facingMode } },
      audio: false,
    });
    cameraVideo.srcObject = state.stream;
    await cameraVideo.play();
    cameraArea.hidden = false;
    byId("camera-open").hidden = true;
    byId("camera-close").hidden = false;
    byId("camera-switch").disabled = false;
    byId("camera-capture").disabled = false;
    byId("camera-status").textContent = "카메라가 열렸습니다. 닫기 또는 전환 시 카메라 트랙을 해제합니다.";
  } catch (error) {
    stopCamera();
    byId("camera-status").textContent =
      `카메라를 열지 못했습니다: ${error.message || "권한이나 장치를 확인하세요."} 사진 업로드를 이용할 수 있습니다.`;
  }
}

async function switchCamera() {
  state.facingMode = state.facingMode === "environment" ? "user" : "environment";
  await openCamera();
}

async function captureCameraFrame() {
  if (!state.stream || !cameraVideo.videoWidth) {
    byId("camera-status").textContent = "카메라 프레임을 아직 사용할 수 없습니다.";
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cameraVideo.videoWidth;
  canvas.height = cameraVideo.videoHeight;
  canvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  if (!blob) {
    showError("카메라 이미지를 준비하지 못했습니다.");
    return;
  }
  stopCamera();
  await inspectFile(new File([blob], "camera-capture.jpg", { type: "image/jpeg" }));
}

function updateReviewControls() {
  const hasDraft = Boolean(draftEditor.value.trim()) && !draftEditor.disabled;
  reviewComplete.disabled = !hasDraft;
  downloadButton.disabled = !hasDraft || !reviewComplete.checked;
}

async function createExerciseDraft() {
  try {
    clearError();
    byId("report-status").textContent = "연습용 템플릿을 만드는 중입니다…";
    const response = await requestJson("/api/reports/exercise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(inspectionPayload()),
    });
    state.draftSource = response.source;
    draftEditor.value = response.draft;
    draftEditor.disabled = false;
    reviewComplete.checked = false;
    byId("report-status").textContent = response.source_label;
    updateReviewControls();
  } catch (error) {
    byId("report-status").textContent = "";
    showError(error.message);
  }
}

async function createGeminiDraft() {
  if (!state.currentResult) {
    byId("report-status").textContent =
      "먼저 이미지를 검사한 뒤 Gemini 초안을 생성하세요.";
    return;
  }
  const apiKey = geminiKey.value.trim();
  if (!apiKey) {
    byId("report-status").textContent = "Gemini API 키를 입력하세요. 키는 저장되지 않습니다.";
    return;
  }
  if (!geminiConsent.checked) {
    byId("report-status").textContent = "무료 티어 데이터 사용 안내를 확인해야 AI 생성을 요청할 수 있습니다.";
    return;
  }
  try {
    clearError();
    byId("report-status").textContent = "Gemini에 텍스트 초안을 요청하는 중입니다…";
    geminiButton.disabled = true;
    const response = await requestJson("/api/reports/gemini", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Gemini-Api-Key": apiKey,
      },
      body: JSON.stringify(inspectionPayload()),
    });
    state.draftSource = response.source;
    draftEditor.value = response.draft;
    draftEditor.disabled = false;
    reviewComplete.checked = false;
    byId("report-status").textContent = `${response.source_label} · ${response.model}`;
    updateReviewControls();
  } catch (error) {
    byId("report-status").textContent = "";
    showError(`Gemini 초안 생성 실패: ${error.message}`);
  } finally {
    geminiButton.disabled = !state.currentResult;
  }
}

async function downloadWordReport() {
  if (!reviewComplete.checked || !draftEditor.value.trim() || !state.draftSource) {
    showError("초안을 수정하고 검토 완료를 확인해야 Word로 다운로드할 수 있습니다.");
    return;
  }
  try {
    clearError();
    downloadButton.disabled = true;
    byId("report-status").textContent = "검토 완료본을 Word 문서로 만드는 중입니다…";
    const response = await fetch("/api/reports/docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        inspection: inspectionPayload(),
        draft: draftEditor.value,
        source: state.draftSource,
        review_complete: reviewComplete.checked,
      }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `문서 생성에 실패했습니다 (${response.status}).`);
    }
    const objectUrl = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = "inspection_report.docx";
    link.click();
    URL.revokeObjectURL(objectUrl);
    byId("report-status").textContent = "사람이 검토한 Word 문서를 다운로드했습니다.";
  } catch (error) {
    byId("report-status").textContent = "";
    showError(error.message);
  } finally {
    updateReviewControls();
  }
}

async function initialize() {
  try {
    const [health, info, samplePayload] = await Promise.all([
      requestJson("/api/health"),
      requestJson("/api/model-info"),
      requestJson("/api/samples"),
    ]);
    byId("model-summary").textContent =
      `${info.dataset.images}장 학습 · 정상 ${info.dataset.normal} / 불량 ${info.dataset.defect} · ` +
      `모델 ${health.model_version} · 임계값 ${Number(info.decision_threshold).toFixed(4)}`;
    const test = info.test_metrics;
    byId("evaluation-summary").textContent =
      `test ${test.images}장 / ${test.groups}개 분리 그룹 · 정확도 ${Number(test.accuracy * 100).toFixed(1)}% · ` +
      `불량 정밀도 ${Number(test.defect_precision * 100).toFixed(1)}% · 불량 재현율 ${Number(test.defect_recall * 100).toFixed(1)}% ` +
      "(test 평가 지표; 현재 사진의 점수와 다름)";
    state.samples = samplePayload.samples;
    sampleSelect.replaceChildren(new Option("시험 샘플 선택", ""));
    for (const sample of state.samples) {
      const className = sample.expected_label === 1 ? "불량" : "정상";
      sampleSelect.add(new Option(`${sample.display_name} (${className})`, sample.id));
    }
    sampleButton.disabled = !sampleSelect.value;
  } catch (error) {
    showError(`앱을 초기화하지 못했습니다: ${error.message}`);
  }
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  stopCamera();
  state.currentFile = file;
  showUploadedPreview(file);
  uploadButton.disabled = false;
  byId("inspection-status").textContent = "";
});

uploadButton.addEventListener("click", () => inspectFile(state.currentFile));
sampleSelect.addEventListener("change", () => {
  sampleButton.disabled = !sampleSelect.value;
});
sampleButton.addEventListener("click", loadSample);
byId("camera-open").addEventListener("click", openCamera);
byId("camera-close").addEventListener("click", () => {
  stopCamera();
  byId("camera-status").textContent = "카메라를 닫고 모든 트랙을 해제했습니다.";
});
byId("camera-switch").addEventListener("click", switchCamera);
byId("camera-capture").addEventListener("click", captureCameraFrame);
exerciseButton.addEventListener("click", createExerciseDraft);
geminiButton.addEventListener("click", createGeminiDraft);
byId("clear-key").addEventListener("click", () => {
  geminiKey.value = "";
  byId("report-status").textContent = "API 키 입력을 지웠습니다.";
});
draftEditor.addEventListener("input", () => {
  reviewComplete.checked = false;
  updateReviewControls();
  byId("report-status").textContent = "초안이 수정되었습니다. 검토를 다시 확인하세요.";
});
reviewComplete.addEventListener("change", updateReviewControls);
downloadButton.addEventListener("click", downloadWordReport);
for (const field of [productName, productMemo]) {
  field.addEventListener("input", () => {
    reviewComplete.checked = false;
    updateReviewControls();
  });
}
window.addEventListener("pagehide", () => {
  stopCamera();
  geminiKey.value = "";
});
window.addEventListener("beforeunload", () => {
  stopCamera();
  geminiKey.value = "";
});

initialize();
