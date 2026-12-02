// ChromoVision Frontend Controller
document.addEventListener("DOMContentLoaded", () => {
  const page = document.body.dataset.page || "";
  if (page === "home") initHomeDashboard();
  if (page === "detection") initLiveDetection();
  if (page === "upload") initUploadAnalysis();
  if (page === "explorer") initColorExplorer();
  if (page === "history") initHistoryPage();
});

function renderAnalysisResult(containerId, data) {
  const el = document.getElementById(containerId);
  if (!el) return;

  if (!data || data.num_cards === 0) {
    el.innerHTML = `
      <div class="alert-err" style="background:rgba(245,158,11,0.12); border-color:#f59e0b; color:#fde68a;">
        <b>No Physical Color Card Detected.</b> Try adjusting Sensitivity, lowering Min Area, or switching to Manual ROI mode.
        <div style="margin-top:6px; font-size:12px;">Processing time: ${data ? data.processing_ms : 0} ms (${data ? data.fps : 0} FPS)</div>
      </div>`;
    return;
  }

  const card = data.cards[0];
  const rec = card.recognition;
  const badge = rec.is_uncertain
    ? '<span class="badge badge-err">UNCERTAIN</span>'
    : '<span class="badge badge-live">MATCHED</span>';

  el.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div>
        <div class="kpi-label">Recognized Color (${data.num_cards} card${data.num_cards > 1 ? "s" : ""})</div>
        <div style="font-size:24px; font-weight:700; margin-top:2px;">${rec.color_name} ${badge}</div>
      </div>
      <div style="text-align:right; font-size:12px; color:#94a3b8;">
        <div><b>${data.processing_ms} ms</b> (${data.fps} FPS)</div>
        <div>Similarity: <b>${rec.similarity_score}%</b></div>
      </div>
    </div>

    <div class="swatch-pair">
      <div class="swatch-box">
        <div class="swatch-color" style="background:${rec.hex};"></div>
        <div class="swatch-caption">Extracted (${rec.hex})</div>
      </div>
      <div class="swatch-box">
        <div class="swatch-color" style="background:${rec.closest_reference_hex};"></div>
        <div class="swatch-caption">Closest DB: ${rec.closest_matching_color} (${rec.closest_reference_hex})</div>
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-pill"><span>RGB</span><strong>(${rec.rgb.join(", ")})</strong></div>
      <div class="metric-pill"><span>HEX</span><strong>${rec.hex}</strong></div>
      <div class="metric-pill"><span>HSV</span><strong>(${rec.hsv.join(", ")})</strong></div>
      <div class="metric-pill"><span>CIELAB</span><strong>(${rec.lab.join(", ")})</strong></div>
      <div class="metric-pill"><span>Delta E (CIEDE2000)</span><strong>${rec.delta_e_2000}</strong></div>
      <div class="metric-pill"><span>Color Distance</span><strong>${rec.color_distance} (${rec.method.toUpperCase()})</strong></div>
    </div>
    <p style="font-size:11px; color:#94a3b8; margin:10px 0 0;"><i>${rec.score_note}</i></p>
  `;
}

// 1. HOME DASHBOARD
async function initHomeDashboard() {
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    if (data.status !== "ok") return;

    document.getElementById("stat-total-detections").textContent = data.total_detections;
    document.getElementById("stat-unique-colors").textContent = data.unique_colors;
    document.getElementById("stat-avg-fps").textContent = data.avg_fps + " FPS";
    document.getElementById("stat-db-count").textContent = data.database_size;

    const recentBody = document.getElementById("home-recent-body");
    if (data.recent.length === 0) {
      recentBody.innerHTML = "<tr><td colspan='5' style='color:#94a3b8;'>No detections yet. Visit Live Detection or Upload & Analysis.</td></tr>";
    } else {
      recentBody.innerHTML = data.recent.map(r => `
        <tr>
          <td>${r.timestamp}</td>
          <td><span class="inline-swatch" style="background:${r.hex};"></span><b>${r.color_name}</b></td>
          <td>${r.hex}</td>
          <td>${r.similarity_score}%</td>
          <td>${r.processing_ms} ms</td>
        </tr>`).join("");
    }

    const labels = Object.keys(data.frequency);
    const counts = labels.map(k => data.frequency[k].count);
    const colors = labels.map(k => data.frequency[k].hex);
    const ctx = document.getElementById("home-freq-chart");
    if (ctx && window.Chart) {
      new Chart(ctx, {
        type: "bar",
        data: {
          labels: labels.length ? labels : ["No Data"],
          datasets: [{
            label: "Detections",
            data: counts.length ? counts : [0],
            backgroundColor: colors.length ? colors : ["#334155"],
            borderColor: "#f1f5f9",
            borderWidth: 1,
          }]
        },
        options: {
          responsive: true,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: "#cbd5e1" }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { color: "#cbd5e1", precision: 0 }, grid: { color: "rgba(148,163,184,0.15)" } }
          }
        }
      });
    }
  } catch (err) {
    console.error("Home dashboard error:", err);
  }
}

// 2. LIVE COLOR DETECTION
function initLiveDetection() {
  const video = document.getElementById("webcam-video");
  const canvas = document.getElementById("webcam-canvas");
  const btnStart = document.getElementById("btn-cam-start");
  const btnSnap = document.getElementById("btn-cam-snap");
  const btnStop = document.getElementById("btn-cam-stop");
  const chkStream = document.getElementById("chk-cam-stream");
  const badge = document.getElementById("cam-status-badge");
  const errBox = document.getElementById("cam-error-box");
  const modeSel = document.getElementById("det-mode");
  const roiPanel = document.getElementById("roi-controls-panel");

  let stream = null;
  let autoLoop = false;
  let busy = false;

  modeSel.addEventListener("change", () => {
    roiPanel.style.display = modeSel.value === "manual" ? "block" : "none";
  });

  function showErr(msg) {
    if (!msg) { errBox.style.display = "none"; return; }
    errBox.style.display = "block";
    errBox.textContent = msg;
  }

  btnStart.addEventListener("click", async () => {
    showErr("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showErr("Browser webcam API unavailable. Use localhost or HTTPS.");
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "environment" },
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      badge.textContent = "LIVE";
      badge.className = "badge badge-live";
      btnStart.disabled = true;
      btnSnap.disabled = false;
      btnStop.disabled = false;
    } catch (err) {
      showErr("Camera permission/device error: " + err.message);
      badge.textContent = "ERROR";
      badge.className = "badge badge-err";
    }
  });

  btnStop.addEventListener("click", () => {
    autoLoop = false;
    chkStream.checked = false;
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    video.srcObject = null;
    badge.textContent = "STOPPED";
    badge.className = "badge";
    btnStart.disabled = false;
    btnSnap.disabled = true;
    btnStop.disabled = true;
  });

  async function processFrame() {
    if (!stream || video.videoWidth === 0 || busy) return;
    busy = true;
    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL("image/jpeg", 0.82);

      const payload = {
        image_base64: dataUrl,
        source: "web_webcam",
        mode: modeSel.value,
        method: document.getElementById("det-algo").value,
        extraction: document.getElementById("det-extract").value,
        sensitivity: parseFloat(document.getElementById("det-sensitivity").value),
        min_area: parseInt(document.getElementById("det-min-area").value, 10),
        show_boxes: document.getElementById("det-show-boxes").checked,
        show_info: document.getElementById("det-show-info").checked,
        roi_x: parseFloat(document.getElementById("roi-x").value),
        roi_y: parseFloat(document.getElementById("roi-y").value),
        roi_w: parseFloat(document.getElementById("roi-w").value),
        roi_h: parseFloat(document.getElementById("roi-h").value),
      };

      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.status === "ok") {
        document.getElementById("live-annotated-img").src = data.annotated_image;
        if (data.warped_roi_image) {
          document.getElementById("live-warped-img").src = data.warped_roi_image;
        }
        renderAnalysisResult("live-result-panel", data);
      } else {
        showErr(data.message);
      }
    } catch (err) {
      showErr("Analysis error: " + err.message);
    } finally {
      busy = false;
    }
  }

  btnSnap.addEventListener("click", processFrame);
  chkStream.addEventListener("change", () => {
    autoLoop = chkStream.checked;
    if (autoLoop) {
      (async function loop() {
        while (autoLoop && stream) {
          await processFrame();
          await new Promise(r => setTimeout(r, 140));
        }
      })();
    }
  });
}

// 3. IMAGE UPLOAD & ANALYSIS
function initUploadAnalysis() {
  const dropzone = document.getElementById("upload-dropzone");
  const fileInput = document.getElementById("upload-file-input");
  const btnAnalyze = document.getElementById("btn-analyze-upload");
  const btnSample = document.getElementById("btn-load-sample");
  const sampleSel = document.getElementById("sample-select");
  const errBox = document.getElementById("upload-error-box");
  let selectedFile = null;

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", e => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      selectedFile = e.dataTransfer.files[0];
      document.getElementById("upload-filename").textContent = "Selected: " + selectedFile.name;
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
      selectedFile = fileInput.files[0];
      document.getElementById("upload-filename").textContent = "Selected: " + selectedFile.name;
    }
  });

  async function runSample() {
    errBox.style.display = "none";
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sample_name: sampleSel.value,
        mode: document.getElementById("up-mode").value,
        method: document.getElementById("up-algo").value,
        extraction: document.getElementById("up-extract").value,
        sensitivity: parseFloat(document.getElementById("up-sensitivity").value),
        min_area: parseInt(document.getElementById("up-min-area").value, 10),
      }),
    });
    const data = await res.json();
    if (data.status === "ok") {
      document.getElementById("upload-annotated-img").src = data.annotated_image;
      if (data.warped_roi_image) document.getElementById("upload-warped-img").src = data.warped_roi_image;
      renderAnalysisResult("upload-result-panel", data);
    } else {
      errBox.style.display = "block";
      errBox.textContent = data.message;
    }
  }

  btnSample.addEventListener("click", runSample);
  btnAnalyze.addEventListener("click", async () => {
    errBox.style.display = "none";
    if (!selectedFile) {
      errBox.style.display = "block";
      errBox.textContent = "Please choose an image file first (or click Analyze Sample).";
      return;
    }
    const formData = new FormData();
    formData.append("image", selectedFile);
    formData.append("mode", document.getElementById("up-mode").value);
    formData.append("method", document.getElementById("up-algo").value);
    formData.append("extraction", document.getElementById("up-extract").value);
    formData.append("sensitivity", document.getElementById("up-sensitivity").value);
    formData.append("min_area", document.getElementById("up-min-area").value);

    const res = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await res.json();
    if (data.status === "ok") {
      document.getElementById("upload-annotated-img").src = data.annotated_image;
      if (data.warped_roi_image) document.getElementById("upload-warped-img").src = data.warped_roi_image;
      renderAnalysisResult("upload-result-panel", data);
    } else {
      errBox.style.display = "block";
      errBox.textContent = data.message;
    }
  });

  if (sampleSel && sampleSel.value) runSample();
}

// 4. COLOR EXPLORER
async function initColorExplorer() {
  const grid = document.getElementById("explorer-grid");
  const search = document.getElementById("explorer-search");
  const family = document.getElementById("explorer-family");
  const picker = document.getElementById("lookup-color-picker");
  const btnLookup = document.getElementById("btn-lookup-color");

  const res = await fetch("/api/colors");
  const data = await res.json();
  const colors = data.colors || [];

  const families = ["All", ...new Set(colors.map(c => c.family))];
  family.innerHTML = families.map(f => `<option value="${f}">${f}</option>`).join("");

  function renderGrid() {
    const q = search.value.trim().toLowerCase();
    const fam = family.value;
    const filtered = colors.filter(c => {
      const matchText = c.name.toLowerCase().includes(q) || c.hex.toLowerCase().includes(q);
      const matchFam = fam === "All" || c.family === fam;
      return matchText && matchFam;
    });
    grid.innerHTML = filtered.map(c => `
      <div class="color-tile">
        <div class="color-tile-swatch" style="background:${c.hex};"></div>
        <div class="color-tile-body">
          <div class="color-tile-name">${c.name}</div>
          <div class="color-tile-meta">
            ${c.hex} | ${c.family}<br>
            RGB: (${c.rgb.join(", ")})<br>
            LAB: (${c.lab.join(", ")})
          </div>
        </div>
      </div>`).join("");
  }

  search.addEventListener("input", renderGrid);
  family.addEventListener("change", renderGrid);
  renderGrid();

  btnLookup.addEventListener("click", async () => {
    const r = await fetch("/api/lookup_color", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hex: picker.value, method: "combined" }),
    });
    const out = await r.json();
    if (out.status === "ok") {
      const rec = out.result;
      document.getElementById("lookup-result").innerHTML = `
        <b>Closest Match:</b> ${rec.color_name} (Ref: ${rec.closest_matching_color}) |
        <b>ΔE2000:</b> ${rec.delta_e_2000} | <b>Similarity:</b> ${rec.similarity_score}% |
        <b>RGB:</b> (${rec.rgb.join(", ")}) | <b>HSV:</b> (${rec.hsv.join(", ")})
      `;
    }
  });
}

// 5. DETECTION HISTORY
async function initHistoryPage() {
  const tbody = document.getElementById("history-table-body");
  const btnClear = document.getElementById("btn-clear-history");
  let chartInstance = null;

  async function loadHistory() {
    const res = await fetch("/api/history");
    const data = await res.json();
    const rows = data.history || [];

    if (rows.length === 0) {
      tbody.innerHTML = "<tr><td colspan='8' style='color:#94a3b8;'>No detection history recorded yet.</td></tr>";
    } else {
      tbody.innerHTML = rows.map(r => `
        <tr>
          <td>${r.timestamp}</td>
          <td>${r.source}</td>
          <td>${r.method.toUpperCase()}</td>
          <td><span class="inline-swatch" style="background:${r.hex};"></span><b>${r.color_name}</b></td>
          <td>(${r.rgb.join(", ")})</td>
          <td>${r.hex}</td>
          <td>${r.delta_e_2000} (${r.similarity_score}%)</td>
          <td>${r.processing_ms} ms</td>
        </tr>`).join("");
    }

    const freq = {};
    rows.forEach(r => {
      if (!freq[r.color_name]) freq[r.color_name] = { count: 0, hex: r.hex };
      freq[r.color_name].count += 1;
    });
    const labels = Object.keys(freq);
    const ctx = document.getElementById("history-freq-chart");
    if (ctx && window.Chart) {
      if (chartInstance) chartInstance.destroy();
      chartInstance = new Chart(ctx, {
        type: "bar",
        data: {
          labels: labels.length ? labels : ["Empty"],
          datasets: [{
            label: "Detections",
            data: labels.length ? labels.map(k => freq[k].count) : [0],
            backgroundColor: labels.length ? labels.map(k => freq[k].hex) : ["#334155"],
            borderColor: "#f1f5f9",
            borderWidth: 1,
          }]
        },
        options: {
          responsive: true,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: "#cbd5e1" } },
            y: { beginAtZero: true, ticks: { color: "#cbd5e1", precision: 0 } }
          }
        }
      });
    }
  }

  btnClear.addEventListener("click", async () => {
    await fetch("/api/clear_history", { method: "POST" });
    await loadHistory();
  });

  await loadHistory();
}
