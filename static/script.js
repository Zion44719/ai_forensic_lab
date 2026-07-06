(function () {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const scanstrip = document.getElementById("scanstrip");
  const statusLine = document.getElementById("statusLine");
  const errorBanner = document.getElementById("errorBanner");
  const results = document.getElementById("results");
  const exhibitList = document.getElementById("exhibitList");
  const caseId = document.getElementById("caseId");
  const fileNameEl = document.getElementById("fileName");
  const exhibitCountEl = document.getElementById("exhibitCount");
  const elapsedEl = document.getElementById("elapsed");
  const verdictWord = document.getElementById("verdictWord");
  const verdictSub = document.getElementById("verdictSub");

  const EXHIBIT_SEQUENCE_LABELS = [
    "EXHIBIT A -- Metadata & Container Analysis",
    "EXHIBIT B -- Error Level Analysis",
    "EXHIBIT C -- Frequency-Domain Analysis",
    "EXHIBIT D -- Noise Residual Consistency",
    "EXHIBIT E -- Learned Classifier",
  ];

  let statusInterval = null;

  function tierFor(score) {
    if (score < 0.30) return "clear";
    if (score < 0.55) return "caution";
    return "flag";
  }

  function startScanning() {
    scanstrip.classList.add("active");
    let i = 0;
    statusLine.textContent = "RUNNING " + EXHIBIT_SEQUENCE_LABELS[0] + " ...";
    statusInterval = setInterval(() => {
      i = (i + 1) % EXHIBIT_SEQUENCE_LABELS.length;
      statusLine.textContent = "RUNNING " + EXHIBIT_SEQUENCE_LABELS[i] + " ...";
    }, 900);
  }

  function stopScanning(finalText) {
    scanstrip.classList.remove("active");
    if (statusInterval) clearInterval(statusInterval);
    statusLine.textContent = finalText;
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.style.display = "block";
  }

  function clearError() {
    errorBanner.style.display = "none";
    errorBanner.textContent = "";
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function renderExhibit(ex) {
    const wrap = document.createElement("div");
    wrap.className = "exhibit";

    if (ex.error) {
      wrap.innerHTML = `
        <div class="exhibit-head">
          <div><span class="exhibit-tag">${escapeHtml(ex.exhibit_id)}</span><span class="exhibit-label">${escapeHtml(ex.label)}</span></div>
          <div class="exhibit-score">ERROR</div>
        </div>
        <div class="unavailable">This exhibit failed to run: ${escapeHtml(ex.error)}</div>`;
      return wrap;
    }

    const tier = tierFor(ex.score);
    const pct = Math.round(Math.min(1, Math.max(0, ex.score)) * 100);
    const detail = ex.detail || {};
    const note = detail.note || "";
    const findings = detail.findings || [];

    let mapHtml = "";
    const mapPath = detail.ela_map_path || detail.spectrum_map_path || detail.noise_map_path;
    if (mapPath) {
      let cap = "VISUALIZATION";
      if (detail.ela_map_path) cap = "ELA HEATMAP";
      if (detail.spectrum_map_path) cap = "FFT SPECTRUM";
      if (detail.noise_map_path) cap = "NOISE MAP";
      mapHtml = `
        <div class="exhibit-map">
          <img src="${mapPath}" alt="${cap}">
          <div class="cap">${cap}</div>
        </div>`;
    }

    let findingsHtml = "";
    if (findings.length) {
      findingsHtml = findings
        .map((f) => `<div class="finding ${escapeHtml(f.severity)}">[${escapeHtml(f.severity)}] <strong>${escapeHtml(f.label)}</strong> -- ${escapeHtml(f.detail)}</div>`)
        .join("");
    }

    let classifierExtra = "";
    if (ex.exhibit_id === "E") {
      classifierExtra = `<div class="finding info">Fake probability: ${(detail.fake_probability * 100).toFixed(1)}% &middot; ${escapeHtml(detail.note || "")}</div>`;
    }

    wrap.innerHTML = `
      <div class="exhibit-head">
        <div><span class="exhibit-tag">${escapeHtml(ex.exhibit_id)}</span><span class="exhibit-label">${escapeHtml(ex.label)}</span></div>
        <div class="exhibit-score">score ${ex.score.toFixed(3)} &middot; weight ${ex.weight.toFixed(2)}</div>
      </div>
      <div class="meter"><div class="meter-fill tier-${tier}" style="width:${pct}%"></div></div>
      <div class="exhibit-body">
        <div class="exhibit-text">
          ${note ? `<p class="note">${escapeHtml(note)}</p>` : ""}
          ${findingsHtml}
          ${classifierExtra}
        </div>
        ${mapHtml}
      </div>`;
    return wrap;
  }

  function renderClassifierUnavailable(classifierInfo) {
    if (!classifierInfo || classifierInfo.available) return null;
    const wrap = document.createElement("div");
    wrap.className = "exhibit";
    wrap.innerHTML = `
      <div class="exhibit-head">
        <div><span class="exhibit-tag">E</span><span class="exhibit-label">Learned Classifier (FaceForensics++ / DFDC / Celeb-DF)</span></div>
        <div class="exhibit-score">not run</div>
      </div>
      <div class="unavailable">${escapeHtml(classifierInfo.reason || "Not available.")}</div>`;
    return wrap;
  }

  function renderResults(payload) {
    exhibitList.innerHTML = "";
    payload.exhibits.forEach((ex) => exhibitList.appendChild(renderExhibit(ex)));

    if (!payload.exhibits.some((e) => e.exhibit_id === "E")) {
      const unavailable = renderClassifierUnavailable(payload.classifier);
      if (unavailable) exhibitList.appendChild(unavailable);
    }

    const tier = payload.verdict === "clean" ? "clear" : payload.verdict === "caution" ? "caution" : "flag";
    verdictWord.textContent = payload.verdict.toUpperCase();
    verdictWord.className = "verdict-word tier-" + tier;
    verdictSub.textContent = `${payload.verdict_label} -- overall score ${payload.overall_score.toFixed(3)}`;

    caseId.textContent = payload.case_id || "--";
    exhibitCountEl.textContent = payload.exhibits.length;
    elapsedEl.textContent = payload.elapsed_seconds.toFixed(2) + "s";

    results.style.display = "block";
  }

  async function analyzeFile(file) {
    clearError();
    results.style.display = "none";
    fileNameEl.textContent = file.name;
    caseId.textContent = "--";
    exhibitCountEl.textContent = "--";
    elapsedEl.textContent = "--";
    startScanning();

    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await fetch("/analyze", { method: "POST", body: formData });
      const payload = await resp.json();
      if (!resp.ok) {
        stopScanning("analysis failed");
        showError(payload.error || "Analysis failed.");
        return;
      }
      stopScanning("analysis complete -- " + payload.exhibits.length + " exhibits run");
      renderResults(payload);
    } catch (err) {
      stopScanning("analysis failed");
      showError("Request failed: " + err.message);
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) analyzeFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) analyzeFile(file);
  });
})();
