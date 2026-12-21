"use strict";

const get = id => document.getElementById(id);
const image = get("image");
const boxes = get("boxes");
const upload = get("upload");
const dropZone = get("drop-zone");
const retry = get("retry-analysis");
const pasteButton = get("paste-photo");
const clipboardFormats = new Map([
  ["image/png", "png"], ["image/jpeg", "jpg"], ["image/webp", "webp"],
  ["image/heic", "heic"], ["image/heif", "heif"],
]);
const inputs = [get("camera"), get("album")];
const maximumSize = 15 * 1024 * 1024;
const minimumAnalysisProgressMs = 1000;
const comparison = get("comparison");
const photo = get("photo");
const stage = image.parentElement;
const hoverPointer = matchMedia("(hover: hover) and (pointer: fine)");
const referenceImage = get("reference-image");
const comparisonArrows = new Map([
  ["ArrowLeft", -1], ["ArrowUp", -1], ["ArrowRight", 1], ["ArrowDown", 1],
]);
let chosenFile = null;
let analyzing = false;
let objectUrl = null;
let resultPreview = null;
let dragDepth = 0;
let detections = [];
let currentComparison = null;
let pinnedComparison = null;

function message(id, text = "") {
  const element = get(id);
  element.textContent = text;
  element.hidden = !text;
}

function resetPhoto() {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  resultPreview = null;
  detections = [];
  closeComparison();
  image.removeAttribute("src");
  photo.hidden = true;
  boxes.replaceChildren();
}

function selectPhoto(file) {
  if (!file || analyzing) return;
  retry.hidden = true;
  resetPhoto();
  message("error");
  chosenFile = file.size <= maximumSize && file.size > 0 ? file : null;
  dropZone.hidden = Boolean(chosenFile);
  message("selected", chosenFile?.name);
  if (!chosenFile) {
    message("error", file.size ? "사진은 최대 15 MiB까지 올릴 수 있습니다." : "빈 파일입니다. 다른 사진을 선택해 주세요.");
    return;
  }
  objectUrl = URL.createObjectURL(chosenFile);
  image.src = objectUrl;
  requestAnalysis();
}

function clipboardImageType(file) {
  return clipboardFormats.has(file.type)
    || /\.(png|jpe?g|webp|heic|heif)$/i.test(file.name);
}

document.addEventListener("paste", event => {
  if (upload.hidden || analyzing || !event.clipboardData) return;
  const clipboard = event.clipboardData;
  const files = Array.from(clipboard.files);
  const pasted = files.length ? files : Array.from(clipboard.items)
    .filter(item => item.kind === "file")
    .map(item => item.getAsFile())
    .filter(Boolean);
  if (!pasted.length) return;
  event.preventDefault();
  const images = pasted.filter(clipboardImageType);
  if (images.length === 1) selectPhoto(images[0]);
  else if (images.length > 1) message("error", "사진 한 장만 붙여넣어 주세요.");
  else message("error", "JPEG, PNG, WebP 또는 HEIC 이미지를 붙여넣어 주세요.");
});

if (navigator.clipboard?.read) {
  pasteButton.hidden = false;
  pasteButton.addEventListener("click", async () => {
    if (upload.hidden || analyzing || pasteButton.disabled) return;
    pasteButton.disabled = true;
    message("error");
    try {
      const clipboard = await navigator.clipboard.read();
      const images = clipboard.flatMap(item => {
        const type = item.types.find(type => clipboardFormats.has(type));
        return type ? [{item, type}] : [];
      });
      if (images.length !== 1) {
        if (!upload.hidden && !analyzing) {
          message("error", images.length ? "사진 한 장만 붙여넣어 주세요." : "클립보드에서 붙여넣을 이미지를 찾지 못했습니다.");
        }
        return;
      }
      const [{item, type}] = images;
      const image = await item.getType(type);
      if (!upload.hidden && !analyzing) {
        selectPhoto(new File([image], `클립보드 이미지.${clipboardFormats.get(type)}`, {type}));
      }
    } catch {
      if (!upload.hidden && !analyzing) message("error", "클립보드를 읽지 못했습니다. 붙여넣기 단축키나 앨범에서 선택을 사용해 주세요.");
    } finally {
      pasteButton.disabled = analyzing;
    }
  });
}

function isFileDrag(event) {
  return Array.from(event.dataTransfer?.types ?? []).includes("Files");
}

function clearDropHighlight() {
  dragDepth = 0;
  dropZone.classList.remove("is-drop-target");
}

dropZone.addEventListener("dragenter", event => {
  if (!isFileDrag(event) || get("choose").disabled) return;
  dragDepth += 1;
  dropZone.classList.add("is-drop-target");
});

dropZone.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) clearDropHighlight();
});

document.addEventListener("dragover", event => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  const acceptsDrop = dropZone.contains(event.target) && !get("choose").disabled;
  event.dataTransfer.dropEffect = acceptsDrop ? "copy" : "none";
});

document.addEventListener("drop", event => {
  clearDropHighlight();
  if (!isFileDrag(event)) return;
  event.preventDefault();
  if (!dropZone.contains(event.target) || get("choose").disabled) return;
  const files = event.dataTransfer.files;
  if (files.length !== 1) {
    message("error", "사진 한 장만 끌어다 놓아 주세요.");
    return;
  }
  selectPhoto(files[0]);
});
document.addEventListener("dragend", clearDropHighlight);

function alignBoxes() {
  if (!resultPreview || !image.naturalWidth) return;
  const scale = Math.min(image.clientWidth / resultPreview.width, image.clientHeight / resultPreview.height);
  const width = resultPreview.width * scale;
  const height = resultPreview.height * scale;
  boxes.style.left = `${(image.clientWidth - width) / 2}px`;
  boxes.style.top = `${(image.clientHeight - height) / 2}px`;
  boxes.style.width = `${width}px`;
  boxes.style.height = `${height}px`;
  for (const mark of boxes.children) {
    const score = mark.querySelector(".box-score");
    const warning = mark.querySelector(".box-warning");
    const left = boxes.offsetLeft + mark.offsetLeft;
    const top = boxes.offsetTop + mark.offsetTop;
    const available = stage.clientWidth - left - 4;
    score.style.left = `${Math.min(0, available - score.offsetWidth)}px`;
    score.classList.toggle("at-top", top < score.offsetHeight + 4);
    if (warning) {
      warning.style.left = `${Math.min(0, available - warning.offsetWidth)}px`;
      const room = stage.clientHeight - top - mark.offsetHeight;
      warning.classList.toggle("at-bottom", room < warning.offsetHeight + 4);
    }
  }
  positionComparison();
}

function activate(number) {
  for (const button of boxes.children) {
    const selected = Number(button.dataset.number) === number;
    button.classList.toggle("is-selected", selected);
    button.setAttribute("aria-expanded", String(selected));
  }
}

function positionComparison() {
  if (!currentComparison || comparison.hidden) return;
  const mark = boxes.children[detections.indexOf(currentComparison)];
  if (!mark) return;
  const middle = boxes.offsetLeft + mark.offsetLeft + mark.offsetWidth / 2;
  const boxTop = boxes.offsetTop + mark.offsetTop;
  const above = boxTop - mark.querySelector(".box-score").offsetHeight - 10;
  const below = boxTop + mark.offsetHeight + (currentComparison.review_recommended ? 30 : 9);
  const height = comparison.offsetHeight;
  const width = comparison.offsetWidth;
  const useAbove = above >= height || above >= stage.clientHeight - below;
  const left = Math.max(4, Math.min(middle - width / 2, stage.clientWidth - width - 4));
  const top = Math.max(4, Math.min(useAbove ? above - height : below, stage.clientHeight - height - 4));
  comparison.style.left = `${left}px`;
  comparison.style.top = `${top}px`;
  stage.style.marginBottom = `${Math.max(0, top + height - stage.clientHeight)}px`;
}

function drawComparisonCrop() {
  if (!currentComparison || !image.complete || !image.naturalWidth) return;
  const [x1, y1, x2, y2] = currentComparison.box;
  const width = (x2 - x1) * image.naturalWidth;
  const height = (y2 - y1) * image.naturalHeight;
  const scale = Math.min(1, 320 / Math.max(width, height));
  const canvas = get("comparison-crop");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d").drawImage(
    image, x1 * image.naturalWidth, y1 * image.naturalHeight, width, height,
    0, 0, canvas.width, canvas.height,
  );
}

function showComparison(detection) {
  if (!detection) {
    currentComparison = null;
    comparison.hidden = true;
    stage.style.marginBottom = "";
    activate(null);
    referenceImage.removeAttribute("src");
    return;
  }
  if (currentComparison === detection) return;
  currentComparison = detection;
  activate(detection.number);
  const id = detection.candidate_category_id;
  get("comparison-title").textContent = `${detection.number}번 알약`;
  get("comparison-prediction").textContent = `예측 약제 ${id}`;
  get("reference-caption").textContent = `${id} 기준 사진`;
  referenceImage.alt = `검증 데이터의 약제 ${id} 기준 사진`;
  const referenceUrl = document.body.dataset.referenceUrl + id;
  const sameReference = referenceImage.getAttribute("src") === referenceUrl;
  if (!sameReference || !detection.reference_available) {
    referenceImage.hidden = !detection.reference_available;
    message("reference-status", detection.reference_available ? "" : "기준 사진 없음");
    if (detection.reference_available) referenceImage.src = referenceUrl;
    else referenceImage.removeAttribute("src");
  }
  comparison.hidden = false;
  drawComparisonCrop();
  positionComparison();
}

function closeComparison(restoreFocus = false) {
  if (restoreFocus && currentComparison) {
    boxes.children[detections.indexOf(currentComparison)]?.focus({preventScroll: true});
  }
  pinnedComparison = null;
  showComparison(null);
}

function connectComparison(button, detection) {
  button.dataset.number = detection.number;
  button.setAttribute("aria-controls", "comparison");
  button.setAttribute("aria-expanded", "false");
  button.addEventListener("click", () => {
    if (pinnedComparison === detection && currentComparison === detection) {
      closeComparison();
      return;
    }
    pinnedComparison = detection;
    showComparison(detection);
  });
}

function scoreLabel(detection) {
  const rounded = Math.round(detection.score * 100);
  return detection.review_recommended && rounded >= 95 ? "<95%" : `${rounded}%`;
}

function detectionBox(detection) {
  const {number, box, review_recommended: recommended} = detection;
  const [x1, y1, x2, y2] = box;
  const score = scoreLabel(detection);
  const mark = document.createElement("button");
  mark.type = "button";
  mark.className = recommended ? "box review" : "box";
  mark.style.left = `${x1 * 100}%`;
  mark.style.top = `${y1 * 100}%`;
  mark.style.width = `${(x2 - x1) * 100}%`;
  mark.style.height = `${(y2 - y1) * 100}%`;
  mark.setAttribute("aria-label", `${number}번 알약 / 신뢰도 ${score}${recommended ? " / 확인 필요" : ""}`);
  const badge = label("", "box-score");
  badge.append(label(number, "box-number"), document.createTextNode(`신뢰도 ${score}`));
  mark.append(badge);
  if (recommended) mark.append(label("확인 필요", "box-warning"));
  connectComparison(mark, detection);
  mark.addEventListener("pointerenter", event => {
    if (hoverPointer.matches && event.pointerType === "mouse") showComparison(detection);
  });
  return mark;
}

function label(text, className = "") {
  const element = document.createElement("span");
  element.className = className;
  element.textContent = text;
  return element;
}

function renderResults(result) {
  resetPhoto();
  chosenFile = null;
  resultPreview = result.preview;
  image.src = "data:image/jpeg;base64," + result.preview.data;
  get("title").textContent = "사진 분석 결과";
  message("guidance", result.detections.length ? "" : "검출된 알약이 없습니다. 밝은 배경에서 겹치지 않게 다시 찍어보세요.");
  detections = result.detections;
  boxes.replaceChildren(...detections.map(detectionBox));
  get("again").hidden = false;
  upload.hidden = true;
  get("title").focus();
}

async function requestAnalysis() {
  if (!chosenFile || analyzing) return;
  analyzing = true;
  retry.hidden = true;
  upload.setAttribute("aria-busy", "true");
  const form = new FormData();
  form.append("photo", chosenFile);
  get("take").disabled = true;
  get("choose").disabled = true;
  pasteButton.disabled = true;
  message("error");
  get("analysis-progress").hidden = false;
  const progressStartedAt = performance.now();
  let canRetry = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45000);
  try {
    const response = await fetch(document.body.dataset.predictUrl, {
      method: "POST", body: form, signal: controller.signal,
    });
    if (!response.ok) {
      canRetry = response.status >= 500 || response.status === 408 || response.status === 429;
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : "분석에 실패했습니다. 잠시 뒤 다시 시도해 주세요.");
    }
    const result = await response.json();
    clearTimeout(timeout);
    const remaining = minimumAnalysisProgressMs - (performance.now() - progressStartedAt);
    if (remaining > 0) await new Promise(resolve => setTimeout(resolve, Math.ceil(remaining)));
    renderResults(result);
  } catch (error) {
    const text = controller.signal.aborted ? "분석 응답이 지연되고 있습니다. 잠시 뒤 다시 시도해 주세요."
      : error instanceof TypeError ? "서버와 연결할 수 없습니다. 연결 상태를 확인한 뒤 다시 시도해 주세요."
      : error.message;
    message("error", text);
    retry.hidden = !canRetry;
  } finally {
    clearTimeout(timeout);
    analyzing = false;
    upload.removeAttribute("aria-busy");
    get("take").disabled = false;
    get("choose").disabled = false;
    pasteButton.disabled = false;
    get("analysis-progress").hidden = true;
  }
}

image.addEventListener("load", () => {
  photo.hidden = false;
  alignBoxes();
  drawComparisonCrop();
});
image.addEventListener("error", () => {
  photo.hidden = true;
});
new ResizeObserver(alignBoxes).observe(image);
new ResizeObserver(positionComparison).observe(comparison);
stage.addEventListener("pointerleave", event => {
  if (hoverPointer.matches && event.pointerType === "mouse") showComparison(pinnedComparison);
});
document.addEventListener("click", event => {
  if (currentComparison && !event.target.closest("#comparison, #boxes button")) {
    closeComparison(comparison.contains(document.activeElement));
  }
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && currentComparison) {
    event.preventDefault();
    closeComparison(true);
    return;
  }
  const step = comparisonArrows.get(event.key);
  if (!step || !event.target.closest?.("#boxes, #comparison")) return;
  const index = currentComparison ? detections.indexOf(currentComparison)
    : detections.findIndex(item => item.number === Number(event.target.dataset.number));
  const next = detections[index + step];
  event.preventDefault();
  if (index < 0 || !next) return;
  boxes.children[index + step].focus({preventScroll: true});
  pinnedComparison = next;
  showComparison(next);
});
get("close-comparison").addEventListener("click", () => closeComparison(true));
referenceImage.addEventListener("error", () => {
  if (!currentComparison?.reference_available) return;
  referenceImage.hidden = true;
  message("reference-status", "기준 사진을 불러오지 못했습니다.");
});
get("take").addEventListener("click", () => inputs[0].click());
get("choose").addEventListener("click", () => inputs[1].click());
inputs.forEach(input => input.addEventListener("change", () => {
  const [file] = input.files;
  input.value = "";
  selectPhoto(file);
}));
upload.addEventListener("submit", event => {
  event.preventDefault();
  requestAnalysis();
});
get("again").addEventListener("click", () => {
  resetPhoto();
  get("title").textContent = "알약 탐색기";
  message("guidance", "밝은 배경에 알약 1~4개를 겹치지 않게 놓아주세요.");
  dropZone.hidden = false;
  message("selected");
  get("again").hidden = true;
  upload.hidden = false;
  get("take").focus();
});
