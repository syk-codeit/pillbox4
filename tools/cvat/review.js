"use strict";

const dom = Object.fromEntries(
  Array.from(document.querySelectorAll("[id]"), (element) => [element.id, element]),
);
const checked = new Set();
const issueNames = {
  box_too_small: "박스 크기 오류",
  box_misaligned: "박스 위치 오류",
  missing_box: "라벨 누락",
  box_outside_image: "이미지 범위 밖 박스",
  conflicting_box_labels: "클래스 충돌",
};
let state;
let active;
let showAll = true;
let detailView = "comparison";
let comparePending = false;
let selectedClass;
let referenceZoom = false;
let busy = false;
let decision;

function message(text, warning = false) {
  dom.notice.textContent = text;
  dom.notice.hidden = !text;
  dom.notice.classList.toggle("warning", warning);
}

function create(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

function imageStatus(row) {
  if (row.held) return "보류";
  if (row.changed) return row.apply_error || row.error ? "확인 필요" : "검수 대기";
  if (row.published) return "반영 완료";
  if (row.approved) return "검수 완료";
  return "변경 없음";
}

function labelName(category) {
  return state.names[category] || String(category);
}

function overlap(a, b) {
  const intersection = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])) *
    Math.max(0, Math.min(a[4], b[4]) - Math.max(a[2], b[2]));
  const area = (box) => (box[3] - box[1]) * (box[4] - box[2]);
  return intersection ? intersection / (area(a) + area(b) - intersection) : 0;
}

function compare(before, after) {
  const remaining = new Set(after.keys());
  const removed = [];
  const changes = [];
  for (const [index, box] of before.entries()) {
    const exact = [...remaining].find((n) => box.every((value, i) => value === after[n][i]));
    if (exact === undefined) removed.push(index);
    else {
      remaining.delete(exact);
    }
  }
  const changedAfter = new Set(remaining);
  for (const index of removed) {
    const previous = before[index];
    let match;
    let score = 0;
    for (const candidate of remaining) {
      const next = after[candidate];
      const iou = overlap(previous, next);
      const candidateScore = iou + (previous[0] === next[0] ? 0.4 : 0);
      if (candidateScore > score && (iou > 0.35 || previous[0] === next[0])) {
        match = candidate;
        score = candidateScore;
      }
    }
    if (match === undefined) {
      changes.push(`삭제 / ${labelName(previous[0])}`);
      continue;
    }
    const next = after[match];
    remaining.delete(match);
    const coordinatesChanged = previous.slice(1).some((value, n) => value !== next[n + 1]);
    if (previous[0] !== next[0]) {
      const kind = coordinatesChanged ? "클래스와 박스 변경" : "클래스 변경";
      changes.push(`${kind} / ${labelName(previous[0])} → ${labelName(next[0])}`);
    } else {
      changes.push(`박스 위치 또는 크기 변경 / ${labelName(previous[0])}`);
    }
  }
  for (const index of remaining) changes.push(`추가 / ${labelName(after[index][0])}`);
  return {before: new Set(removed), after: changedAfter, changes};
}

function frameSource(row) {
  return `../api/jobs/${state.job}/data?type=frame&number=${row.frame}&quality=original`;
}

function preview(photo, title, source, boxes, variant = "") {
  const figure = create("figure", `preview ${variant}`);
  const caption = create("figcaption", "", title);
  const canvas = create("div", "image-canvas");
  canvas.style.aspectRatio = `${photo.width} / ${photo.height}`;
  const scene = create("div", "image-scene");
  const image = create("img");
  image.src = source;
  image.alt = title;
  const unavailable = create("p", "class-note warning", "사진을 불러오지 못했습니다.");
  unavailable.hidden = true;
  image.addEventListener("error", () => {
    canvas.hidden = true;
    unavailable.hidden = false;
  });
  scene.append(image, ...boxes);
  canvas.append(scene);
  figure.append(caption, canvas, unavailable);
  return {figure, caption, scene};
}

function photoBox(photo, [category, x1, y1, x2, y2], text = "", style = "") {
  const box = create("span", `box ${style}`);
  box.style.left = `${100 * x1 / photo.width}%`;
  box.style.top = `${100 * y1 / photo.height}%`;
  box.style.width = `${100 * (x2 - x1) / photo.width}%`;
  box.style.height = `${100 * (y2 - y1) / photo.height}%`;
  box.dataset.category = category;
  box.setAttribute("aria-hidden", "true");
  if (text) box.append(create("span", "", text));
  return box;
}

function comparisonPanel(row, key, title, changed) {
  const positions = new Map();
  for (const [index, box] of row[key].entries()) {
    const bounds = box.slice(1).join(",");
    if (!positions.has(bounds)) {
      positions.set(bounds, {box, categories: new Set(), updated: false});
    }
    const position = positions.get(bounds);
    position.categories.add(box[0]);
    position.updated ||= changed.has(index);
  }
  const boxes = [...positions.values()].map(({box, categories, updated}) =>
    photoBox(row, box, [...categories].join(" / "), updated ? "class-box updated" : "class-box"));
  return preview(row, title, frameSource(row), boxes, key === "after" ? "after" : "before").figure;
}

function classConflictBoxes(row, conflicts) {
  const boundsKey = (bounds) => bounds.join(",");
  const byPosition = new Map(conflicts.map((conflict) => [boundsKey(conflict.bounds), conflict.classes]));
  const drawn = new Set();
  const boxes = [];
  for (const box of row.after) {
    const key = boundsKey(box.slice(1));
    const categories = byPosition.get(key);
    if (!categories) {
      boxes.push(photoBox(row, box, String(box[0]), "class-box"));
    } else if (!drawn.has(key)) {
      const overlay = photoBox(row, box, categories.join(" / "), "class-conflict");
      overlay.dataset.categories = categories.join(" ");
      boxes.push(overlay);
      drawn.add(key);
    }
  }
  return boxes;
}

function zoomReference(scene, photo, box) {
  if (!box) {
    scene.style.transform = "";
    return;
  }
  const [, x1, y1, x2, y2] = box;
  const scale = Math.min(3, Math.max(1, 0.66 / Math.max(
    (x2 - x1) / photo.width, (y2 - y1) / photo.height,
  )));
  const edge = 0.5 / scale;
  const center = (a, b, size) => Math.max(edge, Math.min(1 - edge, (a + b) / (2 * size)));
  const dx = 100 * scale * (0.5 - center(x1, x2, photo.width));
  const dy = 100 * scale * (0.5 - center(y1, y2, photo.height));
  scene.style.transform = `translate(${dx}%, ${dy}%) scale(${scale})`;
}

function renderClasses(row) {
  const {classes, conflicts, reference} = row.assistance;
  const missing = classes.filter((item) => item.saved < item.expected);
  const extra = classes.filter((item) => item.saved > item.expected);
  const defaultClass = (!row.error && (missing[0]?.id ?? conflicts[0]?.classes[0] ?? extra[0]?.id))
    || classes[0]?.id;
  if (!classes.some((item) => item.id === selectedClass)) selectedClass = defaultClass;

  const findings = [];
  const addFinding = (label, description) => {
    const item = create("li");
    item.append(create("span", "class-flag", label), create("strong", "", description));
    findings.push(item);
  };
  const describe = (category) => `${category} ${labelName(category)}`;
  if (row.error) {
    addFinding("저장본 확인", "CVAT 저장본 오류를 해결한 뒤 클래스 수를 확인할 수 있습니다.");
  } else {
    for (const item of missing) {
      addFinding("누락 후보", `${describe(item.id)} ${item.expected - item.saved}개`);
    }
    for (const item of extra) {
      addFinding("클래스 수 초과", `${describe(item.id)} ${item.saved - item.expected}개`);
    }
    for (const item of conflicts) {
      addFinding("좌표 중복", item.classes.map(describe).join(" / "));
    }
    if (!findings.length) {
      findings.push(create("li", "class-note", classes.length
        ? "저장본의 클래스별 개수가 파일명과 일치합니다."
        : "파일명에서 예상 클래스를 확인할 수 없습니다."));
    }
  }
  dom["class-findings"].replaceChildren(...findings);

  const title = `CVAT 저장본 / ${row.id}`;
  const current = preview(row, title, frameSource(row), classConflictBoxes(row, conflicts));
  const left = reference ? preview(
    reference,
    `참고 사진 ${reference.id}`,
    `api/reference/${reference.id}`,
    reference.boxes.map((box) => photoBox(reference, box, String(box[0]), "class-box")),
  ) : null;
  const noReference = create("p", "preview class-note", "같은 약 조합의 참고 사진이 없습니다.");
  const zoom = create("button", "secondary reference-zoom");
  zoom.type = "button";
  if (left) left.caption.append(zoom);

  const choices = classes.map((item) => {
    const button = create("button", "secondary", describe(item.id));
    button.type = "button";
    if (!row.error) button.append(create("small", "", `예상 ${item.expected} / 저장 ${item.saved}`));
    button.addEventListener("click", () => {
      selectedClass = item.id;
      updateSelection();
    });
    return button;
  });

  const updateSelection = () => {
    choices.forEach((button, index) => {
      button.setAttribute("aria-pressed", String(classes[index].id === selectedClass));
    });
    for (const box of current.scene.querySelectorAll(".box")) {
      box.classList.toggle("class-selected", box.dataset.category === String(selectedClass) && !box.dataset.categories);
    }
    if (!left) return;
    const focused = reference.boxes.find((box) => box[0] === selectedClass);
    for (const box of left.scene.querySelectorAll(".box")) {
      box.classList.toggle("class-selected", box.dataset.category === String(selectedClass));
    }
    if (!focused) referenceZoom = false;
    zoom.disabled = !focused;
    zoom.textContent = referenceZoom ? "참고 사진 전체" : "선택 약 확대";
    zoom.setAttribute("aria-pressed", String(referenceZoom));
    zoomReference(left.scene, reference, referenceZoom ? focused : null);
  };

  zoom.addEventListener("click", () => {
    referenceZoom = !referenceZoom;
    updateSelection();
  });

  dom["class-choices"].replaceChildren(...choices);
  dom["class-comparison"].replaceChildren(left?.figure || noReference, current.figure);
  updateSelection();
}

function renderComparison(row) {
  const toggle = dom["pending-comparison"];
  toggle.hidden = !row.approved || !row.changed;
  if (toggle.hidden) comparePending = false;
  toggle.textContent = comparePending ? "원본 대비 보기" : "미승인 변경 보기";

  const source = comparePending ? "before" : "original";
  const {before, after, changes} = compare(row[source], row.after);
  dom.comparison.replaceChildren(
    comparisonPanel(row, source, comparePending ? "마지막 승인 라벨" : "원본 라벨", before),
    comparisonPanel(row, "after", "CVAT 저장본", after),
  );
  if (!comparePending) {
    const outside = row.original.filter(([, x1, y1, x2, y2]) =>
      x1 < 0 || y1 < 0 || x2 > row.width || y2 > row.height);
    for (const [category] of outside) {
      changes.unshift(`원본의 이미지 밖 박스 / ${labelName(category)}`);
    }
  }
  dom.changes.replaceChildren(...changes.map((change) => create("li", "", change)));
}

function renderDetailView(row) {
  const classes = detailView === "classes";
  dom["comparison-view"].setAttribute("aria-pressed", String(!classes));
  dom["classes-view"].setAttribute("aria-pressed", String(classes));
  dom["comparison-panel"].hidden = classes;
  dom["classes-panel"].hidden = !classes;
  if (classes) {
    renderClasses(row);
  } else {
    renderComparison(row);
  }
}

function isPending(row) {
  return row.changed && !row.held;
}

function batchRows() {
  return state.rows.filter((row) => isPending(row) && row.apply_error === null);
}

function updateControls() {
  const eligible = state.rows.filter((row) => checked.has(row.id));
  const batchCount = batchRows().length;
  dom["selection-count"].textContent = `선택 ${eligible.length}장`;
  dom.apply.disabled = busy || !eligible.length || eligible.some((row) => row.apply_error || row.error);
  dom["apply-all"].disabled = busy || !batchCount;
  dom["apply-all"].textContent = batchCount ? `일괄 승인 ${batchCount}장` : "일괄 승인";
  dom.hold.disabled = busy || !eligible.length || eligible.every((row) => row.held);
  dom.finalize.disabled = busy || !state.can_finalize;
  dom["finalize-extra"].disabled = busy || !state.extra?.can_finalize;
  dom.refresh.disabled = busy;
}

function render() {
  const visible = showAll ? state.rows : state.rows.filter((row) => row.changed);
  const current = visible.find((row) => row.id === active) || visible[0];
  if (current?.id !== active) {
    active = current?.id;
    comparePending = false;
    selectedClass = undefined;
    referenceZoom = false;
  }
  const pending = state.rows.filter(isPending).length;
  const held = state.rows.filter((row) => row.held).length;
  const needsReview = state.rows.filter((row) => isPending(row) && row.apply_error).length;
  for (const id of checked) if (!state.rows.some((row) => row.id === id && row.changed)) checked.delete(id);
  dom.counts.textContent = `검수 대상 ${state.rows.length}장 / 검수 대기 ${pending - needsReview}장`
    + (needsReview ? ` / 확인 필요 ${needsReview}장` : "");
  dom["show-all"].textContent = showAll ? "검수할 변경만 보기" : "전체 보기";
  dom["show-all"].setAttribute("aria-pressed", showAll);
  dom["cvat-link"].href = `../tasks/1/jobs/${state.job}`;
  dom["image-list"].replaceChildren(...visible.map((row) => {
    const item = create("li");
    const button = create("button", "image-choice");
    button.type = "button";
    if (row.id === active) button.setAttribute("aria-current", "true");
    button.append(create("span", "", `이미지 ${row.id}`), create("span", "row-status", imageStatus(row)));
    button.addEventListener("click", () => {
      if (active !== row.id) {
        comparePending = false;
        selectedClass = undefined;
        referenceZoom = false;
      }
      active = row.id;
      render();
      dom["image-list"].querySelector("[aria-current=true]").focus();
    });
    item.append(button);
    return item;
  }));
  dom.empty.hidden = Boolean(current);
  dom["detail-panel"].hidden = !current;
  if (current) {
    dom["image-title"].textContent = `이미지 ${current.id}`;
    const subset = current.split === "train" ? "학습셋" : "검증셋";
    const changeType = current.restore ? "이미지 복원" : "기존 라벨 교체";
    dom["image-detail"].textContent = `${issueNames[current.issue] || current.issue} / ${subset} / ${changeType}`;
    dom["edit-image"].href = `../tasks/1/jobs/${state.job}?frame=${current.frame}`;
    renderDetailView(current);
    const imageError = current.apply_error || current.error;
    dom["image-error"].hidden = !imageError;
    dom["image-error"].textContent = imageError || "";
    dom["select-label"].hidden = !current.changed;
    dom["select-image"].checked = checked.has(current.id);
    dom["select-description"].textContent = `${current.id}번 수정 선택`;
  }
  const dataset = state.dataset;
  const currentDataset = dataset ? `현재 수정본 / 학습 ${dataset.train}장 / 검증 ${dataset.validation}장` : "";
  if (pending) {
    dom["final-status"].textContent = [currentDataset, `승인하거나 보류할 변경 ${pending}장`].filter(Boolean).join(" / ");
  } else if (state.can_finalize) {
    dom["final-status"].textContent = `확정 가능 / 학습 ${state.train}장 / 검증 ${state.validation}장 / 보류 ${held}장`;
  } else {
    dom["final-status"].textContent = dataset
      ? `확정 완료 / 학습 ${dataset.train}장 / 검증 ${dataset.validation}장 / 보류 ${dataset.held_images.length}장`
      : "먼저 수정 라벨을 승인해 주세요.";
  }
  dom.finalize.textContent = dataset && dataset.id !== state.revised ? "수정본 다시 확정" : "수정본 확정";

  const extra = state.extra || {error: "확장 수정본 상태를 불러오지 못했습니다."};
  if (extra.error) {
    dom["extra-status"].textContent = extra.error;
  } else if (!extra.dataset) {
    dom["extra-status"].textContent = `생성 전 / 예정 학습 ${extra.train}장 / 검증 ${extra.validation}장`;
  } else if (extra.can_finalize) {
    dom["extra-status"].textContent = `다시 확정 가능 / 예정 학습 ${extra.train}장 / 검증 ${extra.validation}장`;
  } else {
    dom["extra-status"].textContent = `확정 완료 / 학습 ${extra.dataset.train}장 / 검증 ${extra.dataset.validation}장`;
  }
  dom["finalize-extra"].textContent = extra.dataset && extra.can_finalize ? "확장 수정본 다시 확정" : "확장 수정본 확정";
  updateControls();
}

async function api(endpoint, body) {
  const response = await fetch(`api/${endpoint}`, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  } : {cache: "no-store"});
  const payload = await response.json();
  if (!response.ok) {
    const error = new Error(payload.error || "요청을 처리하지 못했습니다.");
    error.status = response.status;
    throw error;
  }
  return payload;
}

async function refresh() {
  if (busy) return;
  busy = true;
  if (state) updateControls();
  try {
    const updated = await api("status");
    if (state && updated.revision !== state.revision) checked.clear();
    state = updated;
    dom.signin.hidden = true;
    dom.workspace.hidden = false;
    render();
  } catch (error) {
    if (error.status === 401) {
      state = undefined;
      dom.workspace.hidden = true;
      dom.signin.hidden = false;
      message("");
    } else {
      message(error.message, true);
    }
  } finally {
    busy = false;
    if (state) updateControls();
  }
}

function confirm(action, batch = false) {
  const rows = batch ? batchRows() : state.rows.filter((row) => checked.has(row.id));
  const extra = action === "finalize-extra" ? state.extra : null;
  decision = {action, batch, revision: extra?.revision ?? state.revision, images: extra ? [] : rows.map((row) => row.id)};
  const count = rows.length;
  if (action === "apply") {
    const restoreCount = rows.filter((row) => row.restore).length;
    const detail = [
      `기존 라벨 교체 ${count - restoreCount}장 / 이미지 복원 ${restoreCount}장.`,
      "승인한 변경은 검수 기록에 저장되고 수정본 확정 시 적용됩니다.",
    ];
    if (batch) {
      const held = state.rows.filter((row) => row.held).length;
      const invalid = state.rows.filter((row) => isPending(row) && row.apply_error).length;
      if (held || invalid) detail.push(`일괄 승인 제외 / 보류 ${held}장 / 확인 필요 ${invalid}장`);
    }
    dom["confirm-title"].textContent = batch ? `변경 ${count}장을 일괄 승인할까요?` : `변경 ${count}장을 승인할까요?`;
    dom["confirm-detail"].textContent = detail.join(" ");
    dom["confirm-action"].textContent = batch ? "일괄 승인 확인" : "승인 확인";
  } else if (action === "hold") {
    dom["confirm-title"].textContent = `변경 ${count}장을 보류할까요?`;
    dom["confirm-detail"].textContent = "저장된 CVAT 수정은 유지되며 이번 학습 데이터에 반영하지 않습니다.";
    dom["confirm-action"].textContent = "보류 확인";
  } else if (extra) {
    dom["confirm-title"].textContent = extra.dataset ? "확장 수정본을 다시 확정할까요?" : "확장 수정본을 확정할까요?";
    dom["confirm-detail"].textContent = `수정본 확정에 사용한 검수 기록 ${extra.approved_count}장을 적용합니다. 복원 ${extra.restored}장 / 학습 ${extra.train}장 / 검증 ${extra.validation}장. yolo-extra-revised/에 저장합니다.`;
    dom["confirm-action"].textContent = "확장 수정본 확정";
  } else {
    const restoreCount = state.rows.filter((row) => row.approved && row.restore).length;
    dom["confirm-title"].textContent = state.dataset ? "수정본을 다시 확정할까요?" : "수정본을 확정할까요?";
    dom["confirm-detail"].textContent = `승인한 ${state.approved_count}장 중 ${restoreCount}장을 복원합니다. 학습 ${state.train}장 / 검증 ${state.validation}장을 yolo-revised/에 저장합니다.`;
    dom["confirm-action"].textContent = "확정 확인";
  }
  dom.confirm.returnValue = "cancel";
  dom.confirm.showModal();
}

for (const view of ["comparison", "classes"]) {
  dom[`${view}-view`].addEventListener("click", () => {
    if (detailView === view) return;
    detailView = view;
    renderDetailView(state.rows.find((row) => row.id === active));
  });
}

dom["pending-comparison"].addEventListener("click", () => {
  comparePending = !comparePending;
  renderComparison(state.rows.find((row) => row.id === active));
});

dom["show-all"].addEventListener("click", () => {
  showAll = !showAll;
  render();
});
dom["select-image"].addEventListener("change", (event) => {
  if (event.target.checked) checked.add(active);
  else checked.delete(active);
  updateControls();
});
dom.refresh.addEventListener("click", () => {
  message("");
  refresh();
});
for (const action of ["apply", "hold", "finalize", "finalize-extra"]) dom[action].addEventListener("click", () => confirm(action));
dom["apply-all"].addEventListener("click", () => confirm("apply", true));
dom.confirm.addEventListener("close", async () => {
  if (dom.confirm.returnValue !== "confirm") return;
  busy = true;
  updateControls();
  try {
    const {action, revision, images, batch} = decision;
    state = await api(action, {revision, images});
    checked.clear();
    render();
    message({
      apply: batch ? `변경 ${images.length}장을 일괄 승인했습니다.` : "선택한 수정 라벨을 검수 기록에 저장했습니다.",
      hold: "선택한 변경을 보류했습니다.",
      finalize: "yolo-revised/에 수정본을 확정했습니다.",
      "finalize-extra": "yolo-extra-revised/에 확장 수정본을 확정했습니다.",
    }[action]);
  } catch (error) {
    busy = false;
    if (error.status === 409 || error.status === 401) await refresh();
    message(error.message, true);
  } finally {
    busy = false;
    if (state) updateControls();
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && !dom.confirm.open) refresh();
});
refresh();
