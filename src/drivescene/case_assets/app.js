"use strict";

const tasks = {perception: "感知", prediction: "预测", planning: "规划", behavior: "自车行为"};
const outcomes = {improved: "微调后匹配", regressed: "微调后失配", both_miss: "两者均失配", both_match: "两者均匹配"};
const changeLabels = {regressed: "微调退步", improved: "微调修正", both_miss: "两版都错", both_match: "两版都对", unparsed: "无法解析"};
const cameras = {CAM_FRONT_LEFT: "左前", CAM_FRONT: "正前", CAM_FRONT_RIGHT: "右前", CAM_BACK_LEFT: "左后", CAM_BACK: "正后", CAM_BACK_RIGHT: "右后"};
const directions = {all: "全部方向", front: "正前", front_left: "左前", front_right: "右前", back: "正后", back_left: "左后", back_right: "右后"};
const conditions = {six_views: "正确六视角", front_only: "仅正前视角", text_only: "仅问题文字", swapped_views: "互换六视角（按原图评分）"};
const models = {base: "原始 Qwen3-VL", lora: "LoRA 微调后"};
const byId = id => document.getElementById(id);
const percentage = value => `${(value * 100).toFixed(2)}%`;
const number = value => value.toLocaleString("zh-CN");

let cases = [];
let selected = null;
let catalog;
let changes;
let comparing = false;
let showBoxes = false;

function element(tag, text = "", className = "") {
  const item = document.createElement(tag);
  if (className) item.className = className;
  item.textContent = text;
  return item;
}

function addOptions(select, options) {
  for (const [key, label] of Object.entries(options)) {
    const option = element("option", label);
    option.value = key;
    select.append(option);
  }
}

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function renderOverview(stats) {
  const overview = byId("overview");
  overview.replaceChildren();
  stats.forEach(([label, value]) => {
    const card = element("div", "", "stat");
    card.append(element("strong", value), element("span", label));
    overview.append(card);
  });
}

function drawBoxes(image, canvas, boxes) {
  canvas.hidden = !showBoxes || !boxes.length;
  if (canvas.hidden || !image.naturalWidth) return;
  // 以原图像素为坐标，画布与图像一起缩放。
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.font = "bold 32px sans-serif";
  ctx.lineWidth = 5;
  for (const item of boxes) {
    const [x, y, right, bottom] = item.box;
    ctx.strokeStyle = "#ffe168";
    ctx.strokeRect(x, y, right - x, bottom - y);
    const width = ctx.measureText(item.object).width + 16;
    const left = Math.min(x, canvas.width - width);
    const top = Math.max(0, y - 40);
    ctx.fillStyle = "#ffe168";
    ctx.fillRect(left, top, width, 40);
    ctx.fillStyle = "#121a1a";
    ctx.fillText(item.object, left + 8, top + 31);
  }
}

function cameraButton(view, boxes) {
  const title = cameras[view.name] || view.name;
  const button = element("button", "", "camera");
  button.type = "button";
  button.setAttribute("aria-label", `放大${title}相机画面`);
  const image = element("img");
  image.alt = `${title}相机画面`;
  image.loading = "lazy";
  const canvas = element("canvas");
  canvas.hidden = true;
  image.onload = () => drawBoxes(image, canvas, boxes);
  image.src = view.url;
  button.append(image, canvas, element("span", title));
  button.addEventListener("click", () => {
    byId("image-label").textContent = `${title}相机 · ${view.name}`;
    const large = byId("large-image");
    const overlay = byId("image-dialog").querySelector("canvas");
    overlay.hidden = true;
    large.alt = image.alt;
    large.onload = () => drawBoxes(large, overlay, boxes);
    large.src = view.url;
    byId("image-dialog").showModal();
  });
  return button;
}

function answerCard(name, text, match) {
  const card = element("section", "", "answer-card");
  const top = element("div", "", "answer-top");
  top.append(element("h3", name));
  if (match !== undefined) {
    let status = match ? "文本匹配" : "文本失配";
    if (comparing) status = match === null ? "无法解析" : (match ? "正确" : "错误");
    top.append(element("span", status, `badge ${match ? "matched" : "missed"}`));
  }
  card.append(top, element("p", text || "（空回答）", "answer-text"));
  return card;
}

function changeTitle(row) {
  return `${row.pair_id} · 第 ${row.position} 题`;
}

function changeControls(row, visible) {
  const controls = element("div", "", "controls");
  const index = visible.indexOf(row);
  function jump(label, target) {
    const button = element("button", label, "button");
    button.disabled = !target;
    button.onclick = () => {
      selected = target.case_number;
      renderCases();
      byId("case-list").querySelector('[aria-pressed="true"]')?.scrollIntoView({block: "nearest"});
    };
    controls.append(button);
  }
  jump("上一题", visible[index - 1]);
  controls.append(element("span", `${index + 1} / ${visible.length}`, "case-index"));
  jump("下一题", visible[index + 1]);
  const peer = cases.find(item => item.pair_id === row.pair_id && item.position !== row.position);
  if (peer) {
    const switchScene = element("button", "同题另一场景", "button");
    switchScene.onclick = () => {
      // 同题另一场景可能落在不同的对错分类，保留原列表的筛选和位置。
      renderDetail(peer, visible, row);
    };
    controls.append(switchScene);
  }
  return controls;
}

function renderDetail(row, visible, origin = null) {
  const detail = byId("detail");
  detail.replaceChildren();
  if (!row) {
    detail.append(element("p", "当前筛选没有案例，请调整任务或回答结果。", "empty"));
    return;
  }
  const header = element("div", "", "detail-title");
  const tags = element("div", "", "tags");
  if (comparing) {
    tags.append(element("span", changeTitle(row), "case-index"), element("span", directions[row.direction], "badge"),
      element("span", changeLabels[row.outcome], `badge ${row.outcome}`));
    if (origin) {
      const back = element("button", `返回 ${changeTitle(origin)}`, "button");
      back.onclick = () => renderDetail(origin, visible);
      header.append(back);
    } else {
      header.append(changeControls(row, visible));
    }
  } else {
    tags.append(element("span", `案例 ${row.case_number}`, "case-index"), element("span", tasks[row.task], "badge"),
      element("span", outcomes[row.outcome], `badge ${row.outcome}`));
  }
  header.append(tags, element("h2", row.question));
  if (row.boxes) {
    const toggle = element("label", "", "box-toggle");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.checked = showBoxes;
    checkbox.onchange = () => {
      showBoxes = checkbox.checked;
      renderDetail(row, visible, origin);
    };
    toggle.append(checkbox, `显示 DriveLM 标注框（${row.boxes.length} 个关键物体）`);
    header.append(toggle);
  }
  const imageGrid = element("div", "", "camera-grid");
  for (const name of Object.keys(cameras)) {
    const view = row.cameras.find(item => item.name === name);
    if (view) imageGrid.append(cameraButton(view, (row.boxes || []).filter(box => box.camera === name)));
  }
  const answers = element("div", "", "answer-grid");
  answers.append(answerCard(models.base, row.base, row.base_match), answerCard(models.lora, row.lora, row.lora_match));
  const note = element("p", comparing
    ? "按六视角回答开头的 Yes 或 No 评分。数据集仅标注部分关键物体，编号只在当前帧内有效。"
    : "文本匹配忽略大小写和标点。措辞不同的答案也可能表达同一意思。", "note");
  detail.append(header, imageGrid, answerCard("标准答案", row.answer), answers, note);
}

function renderCases() {
  const task = byId("task").value;
  const outcome = byId("outcome").value;
  const field = comparing ? "direction" : "task";
  const visible = cases.filter(row => (task === "all" || task === row[field]) && (outcome === "all" || outcome === row.outcome));
  if (!visible.some(row => row.case_number === selected)) selected = visible[0]?.case_number;
  byId("case-count").textContent = `${visible.length} / ${cases.length}`;
  const list = byId("case-list");
  list.replaceChildren();
  for (const row of visible) {
    const button = element("button", "", "case-button");
    button.type = "button";
    button.dataset.caseNumber = row.case_number;
    button.setAttribute("aria-pressed", String(row.case_number === selected));
    const meta = element("span", "", "case-meta");
    if (comparing) {
      meta.append(element("span", changeTitle(row)), element("span", changeLabels[row.outcome], row.outcome));
    } else {
      meta.append(element("span", tasks[row.task]), element("span", outcomes[row.outcome]));
    }
    button.append(meta, element("span", row.question, "case-question"));
    button.title = row.question;
    button.addEventListener("click", () => {
      selected = row.case_number;
      for (const candidate of list.querySelectorAll("button")) {
        candidate.setAttribute("aria-pressed", String(Number(candidate.dataset.caseNumber) === selected));
      }
      renderDetail(row, visible);
    });
    list.append(button);
  }
  renderDetail(visible.find(row => row.case_number === selected), visible);
}

function renderExperiment(result) {
  const target = byId("experiment-result");
  target.replaceChildren();
  if (!result.available) {
    target.append(element("p", "对照实验成绩暂未生成。", "empty"));
    const refresh = element("button", "刷新结果", "button");
    refresh.type = "button";
    refresh.addEventListener("click", loadExperiment);
    target.append(refresh);
    return;
  }
  const label = element("label", "观察方向 ");
  const select = element("select");
  addOptions(select, directions);
  label.append(select);
  const table = element("table");
  const heading = table.createTHead().insertRow();
  for (const name of ["输入条件", "原始正确率", "微调正确率", "原始两题全对", "微调两题全对"]) {
    heading.append(element("th", name));
  }
  const body = table.createTBody();
  function update() {
    body.replaceChildren();
    const base = result.models.base[select.value];
    const lora = result.models.lora[select.value];
    for (const [key, condition] of Object.entries(conditions)) {
      const row = body.insertRow();
      row.append(element("th", condition));
      for (const score of [base[key].accuracy, lora[key].accuracy, base[key].pair_both_correct, lora[key].pair_both_correct]) {
        row.append(element("td", percentage(score)));
      }
    }
  }
  select.addEventListener("change", update);
  const scroll = element("div", "", "table-scroll");
  scroll.append(table);
  target.append(element("p", `${result.pairs} 对场景，共 ${result.questions} 道题。每对题目相同，标准答案一正一反。`), label, scroll,
    element("p", "两题全对要求一个场景答 Yes，另一个答 No，且都和各自标准答案一致。互换图像的分数仍按原场景标签计算。", "note"));
  update();
}

async function loadExperiment() {
  byId("experiment-result").replaceChildren(element("p", "正在读取实验结果…", "empty"));
  try {
    renderExperiment(await getJson("/api/ablation"));
  } catch (error) {
    byId("experiment-result").replaceChildren(element("p", `读取结果失败，请刷新页面。${error.message}`, "empty"));
  }
}

function showTab(tab) {
  const experiment = tab === "experiment";
  byId("cases-panel").hidden = experiment;
  byId("experiment-panel").hidden = !experiment;
  for (const name of ["case", "change", "experiment"]) {
    byId(name + "-tab").setAttribute("aria-pressed", String(tab === name));
  }
  if (experiment) return loadExperiment();
  if (!catalog) return;
  comparing = tab === "change";
  cases = comparing ? changes : catalog.cases;
  selected = null;
  const task = byId("task");
  const outcome = byId("outcome");
  task.replaceChildren();
  outcome.replaceChildren();
  byId("task-label").textContent = comparing ? "观察方向" : "任务类别";
  if (comparing) {
    byId("page-title").textContent = "逐题对比";
    byId("description").textContent = "在同一道题的两个场景间切换，查看微调前后的六视角回答。";
    addOptions(task, directions);
    const options = {all: `全部结果（${cases.length}）`};
    for (const [key, label] of Object.entries(changeLabels)) {
      const count = cases.filter(row => row.outcome === key).length;
      if (count || key !== "unparsed") options[key] = `${label}（${count}）`;
    }
    addOptions(outcome, options);
    if (cases.some(row => row.outcome === "regressed")) outcome.value = "regressed";
    const pairs = Map.groupBy(cases, row => row.pair_id);
    const stats = [];
    for (const [model, label] of [["base", "原始"], ["lora", "微调"]]) {
      const right = row => row[model + "_match"] === true;
      const both = [...pairs.values()].filter(pair => pair.length === 2 && pair.every(right));
      stats.push([label + "答对", `${cases.filter(right).length}/${cases.length}`],
        [label + "两题全对", `${both.length}/${pairs.size}`]);
    }
    renderOverview(stats);
  } else {
    byId("page-title").textContent = "驾驶场景案例库";
    byId("description").textContent = "浏览六路相机画面，对照两个模型在同一道题上的回答。";
    addOptions(task, {all: "全部任务", ...tasks});
    addOptions(outcome, {all: "全部结果", ...outcomes});
    const metrics = catalog.metrics;
    renderOverview([["全量验证题", number(metrics.base.count)],
      ["原始模型完全匹配率", percentage(metrics.base.exact_match)],
      ["微调后完全匹配率", percentage(metrics.lora.exact_match)]]);
  }
  renderCases();
}

async function start() {
  for (const id of ["task", "outcome"]) byId(id).addEventListener("change", renderCases);
  for (const tab of ["case", "change", "experiment"]) {
    byId(tab + "-tab").addEventListener("click", () => showTab(tab));
  }
  try {
    catalog = await getJson("/api/cases");
    showTab("case");
    if (catalog.has_changes) {
      changes = (await getJson("/api/changes")).cases;
      byId("change-tab").hidden = !changes.length;
    }
  } catch (error) {
    byId("detail").append(element("p", `读取案例失败，请刷新页面。${error.message}`, "empty"));
  }
}

start();
