"use strict";

const get = id => document.getElementById(id);
const image = get("image");
const boxes = get("boxes");
const items = get("items");
const upload = get("upload");
const analyze = get("analyze");
const inputs = [get("camera"), get("album")];
const maximumSize = 15 * 1024 * 1024;
let chosenFile = null;
let objectUrl = null;
let resultPreview = null;

function message(id, text = "") {
  const element = get(id);
  element.textContent = text;
  element.hidden = !text;
}

function resetPhoto() {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  resultPreview = null;
  image.removeAttribute("src");
  get("photo").hidden = true;
  boxes.replaceChildren();
}

function selectPhoto(event) {
  const [file] = event.currentTarget.files;
  event.currentTarget.value = "";
  if (!file) return;
  resetPhoto();
  message("error");
  chosenFile = file.size <= maximumSize && file.size > 0 ? file : null;
  analyze.disabled = !chosenFile;
  message("selected", chosenFile?.name);
  if (!chosenFile) {
    message("error", file.size ? "사진은 최대 15 MiB까지 올릴 수 있습니다." : "빈 파일입니다. 다른 사진을 선택해 주세요.");
    return;
  }
  objectUrl = URL.createObjectURL(chosenFile);
  image.src = objectUrl;
}

function alignBoxes() {
  if (!resultPreview || !image.naturalWidth) return;
  const scale = Math.min(image.clientWidth / resultPreview.width, image.clientHeight / resultPreview.height);
  const width = resultPreview.width * scale;
  const height = resultPreview.height * scale;
  boxes.style.left = `${(image.clientWidth - width) / 2}px`;
  boxes.style.top = `${(image.clientHeight - height) / 2}px`;
  boxes.style.width = `${width}px`;
  boxes.style.height = `${height}px`;
}

function activate(number) {
  for (const row of items.querySelectorAll("button")) {
    row.setAttribute("aria-pressed", String(Number(row.dataset.number) === number));
  }
  for (const box of boxes.children) {
    box.classList.toggle("selected", Number(box.dataset.number) === number);
  }
}

function detectionRow(detection) {
  const {number, box, category_id: categoryId, score} = detection;
  const [x1, y1, x2, y2] = box;
  const mark = document.createElement("div");
  mark.className = categoryId === null ? "box review" : "box";
  mark.dataset.number = number;
  mark.style.left = `${x1 * 100}%`;
  mark.style.top = `${y1 * 100}%`;
  mark.style.width = `${(x2 - x1) * 100}%`;
  mark.style.height = `${(y2 - y1) * 100}%`;
  mark.append(label(number));
  boxes.append(mark);

  const item = document.createElement("li");
  const row = document.createElement("button");
  row.type = "button";
  row.className = "result-row";
  row.dataset.number = number;
  row.append(label(number, "number"), label(categoryId === null ? "확인 필요" : `약제 ID ${categoryId}`), label(score.toFixed(2), "score"));
  row.addEventListener("click", () => activate(number));
  item.append(row);
  return item;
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
  get("caption").textContent = result.model;
  get("title").textContent = "사진 분석 결과";
  const count = result.detections.length;
  const review = result.detections.filter(item => item.category_id === null).length;
  message("guidance", count ? `낱알 ${count}개 검출${review ? ` / ${review}개 확인 필요` : ""}` : "검출된 알약이 없습니다. 밝은 배경에서 겹치지 않게 다시 찍어보세요.");
  items.replaceChildren(...result.detections.map(detectionRow));
  activate(1);
  get("results-header").hidden = count === 0;
  get("results").hidden = false;
  upload.hidden = true;
  get("title").focus();
}

async function requestAnalysis(event) {
  event.preventDefault();
  if (!chosenFile || analyze.disabled) return;
  const form = new FormData();
  form.append("photo", chosenFile);
  analyze.disabled = true;
  get("take").disabled = true;
  get("choose").disabled = true;
  message("error");
  message("status", "분석 중입니다.");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45000);
  try {
    const response = await fetch(document.body.dataset.predictUrl, {
      method: "POST", body: form, signal: controller.signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : "분석에 실패했습니다. 잠시 뒤 다시 시도해 주세요.");
    }
    renderResults(await response.json());
  } catch (error) {
    const text = controller.signal.aborted ? "분석 응답이 지연되고 있습니다. 잠시 뒤 다시 시도해 주세요."
      : error instanceof TypeError ? "서버와 연결할 수 없습니다. 연결 상태를 확인한 뒤 다시 시도해 주세요."
      : error.message;
    message("error", text);
  } finally {
    clearTimeout(timeout);
    analyze.disabled = !chosenFile;
    get("take").disabled = false;
    get("choose").disabled = false;
    message("status");
  }
}

image.addEventListener("load", () => {
  get("photo").hidden = false;
  get("caption").hidden = !resultPreview;
  alignBoxes();
});
image.addEventListener("error", () => {
  get("photo").hidden = true;
});
new ResizeObserver(alignBoxes).observe(image);
get("take").addEventListener("click", () => inputs[0].click());
get("choose").addEventListener("click", () => inputs[1].click());
inputs.forEach(input => input.addEventListener("change", selectPhoto));
upload.addEventListener("submit", requestAnalysis);
get("again").addEventListener("click", () => {
  resetPhoto();
  get("title").textContent = "약제 사진 분석";
  message("guidance", "밝은 배경에 알약 1~4개를 겹치지 않게 놓아주세요.");
  message("selected");
  get("results").hidden = true;
  upload.hidden = false;
  get("take").focus();
});
