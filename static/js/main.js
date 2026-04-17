/**
 * main.js  –  Forest Fire Detection  –  FireSense AI
 * Handles form submission, API calls, and result rendering.
 */

"use strict";

/* ── Sample values for quick testing ── */
const SAMPLE_DATA = {
  FFMC: 90.6, DMC: 35.4, DC: 669.1, ISI: 6.7,
  temp: 18.0, RH: 33, wind: 0.9, rain: 0.0,
};

/* ── Risk colour map ── */
const RISK_COLOR = {
  Low:    "#4caf50",
  Medium: "#ffaa2a",
  High:   "#f44336",
};

/* ── Gauge colour by probability ── */
function gaugeColor(pct) {
  if (pct < 35) return "linear-gradient(90deg,#2e7d32,#4caf50)";
  if (pct < 60) return "linear-gradient(90deg,#e65100,#ffaa2a)";
  return "linear-gradient(90deg,#b71c1c,#f44336)";
}

/* ─────────────────────────────────────────────────────────────────────────
   MAIN PREDICTION HANDLER
──────────────────────────────────────────────────────────────────────────*/
async function runPrediction() {
  const btn      = document.getElementById("predictBtn");
  const spinner  = document.getElementById("spinner");
  const formSec  = document.getElementById("form-section");
  const resultSec = document.getElementById("result-section");

  /* ── Collect inputs ── */
  const fields = ["FFMC","DMC","DC","ISI","temp","RH","wind","rain"];
  const payload = {};
  let valid = true;

  for (const f of fields) {
    const el = document.getElementById(f);
    if (!el || el.value.trim() === "") {
      el && el.classList.add("input-error");
      valid = false;
    } else {
      el.classList.remove("input-error");
      payload[f] = parseFloat(el.value);
    }
  }

  if (!valid) {
    showToast("⚠️  Please fill in all fields.", "warn");
    return;
  }

  /* ── UI state: loading ── */
  btn.disabled = true;
  resultSec.hidden = true;
  spinner.hidden = false;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!data.success) {
      throw new Error(data.error || "Prediction failed.");
    }

    renderResult(data);

    /* Smooth scroll to result */
    resultSec.hidden = false;
    setTimeout(() => resultSec.scrollIntoView({ behavior: "smooth", block: "start" }), 100);

  } catch (err) {
    console.error("[FireSense] Error:", err);
    showToast("❌  " + err.message, "error");
  } finally {
    spinner.hidden = true;
    btn.disabled = false;
  }
}

/* ─────────────────────────────────────────────────────────────────────────
   RENDER RESULT
──────────────────────────────────────────────────────────────────────────*/
function renderResult(data) {
  const card     = document.getElementById("resultCard");
  const icon     = document.getElementById("resultIcon");
  const verdict  = document.getElementById("resultVerdict");
  const riskEl   = document.getElementById("resultRisk");
  const gaugeFill = document.getElementById("gaugeFill");
  const gaugePct = document.getElementById("gaugePct");
  const featGrid = document.getElementById("featureGrid");

  /* Card theme */
  card.className = "result-card " + (data.fire ? "fire-yes" : "fire-no");

  /* Icon & verdict */
  icon.textContent   = data.fire ? "🔥" : "🌲";
  verdict.textContent = data.label;
  verdict.style.color = data.fire ? "#ff7043" : "#81c784";

  /* Risk badge */
  riskEl.textContent  = `${data.risk} Risk`;
  riskEl.className    = "result-risk risk-" + data.risk.toLowerCase();

  /* Gauge animation (delay for entrance) */
  gaugeFill.style.width      = "0%";
  gaugeFill.style.background = gaugeColor(data.probability);
  setTimeout(() => {
    gaugeFill.style.width = data.probability + "%";
  }, 200);
  animateNumber(gaugePct, 0, data.probability, 1200, v => v.toFixed(1) + "%");

  /* Feature chips */
  const LABELS = {
    FFMC: "FFMC", DMC: "DMC", DC: "DC", ISI: "ISI",
    temp: "Temp (°C)", RH: "Humidity %", wind: "Wind km/h", rain: "Rain mm"
  };
  featGrid.innerHTML = Object.entries(data.features || {})
    .map(([k, v]) => `
      <div class="feat-chip">
        <div class="feat-chip-key">${LABELS[k] || k}</div>
        <div class="feat-chip-val">${v}</div>
      </div>`)
    .join("");
}

/* ─────────────────────────────────────────────────────────────────────────
   RESET
──────────────────────────────────────────────────────────────────────────*/
function resetForm() {
  document.getElementById("result-section").hidden = true;
  document.querySelectorAll("input[type=number]").forEach(el => el.value = "");
  document.getElementById("form-section").scrollIntoView({ behavior: "smooth" });
}

/* ─────────────────────────────────────────────────────────────────────────
   HELPERS
──────────────────────────────────────────────────────────────────────────*/

/** Animate a number counter */
function animateNumber(el, from, to, duration, formatter) {
  const start  = performance.now();
  const update = (now) => {
    const t = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = formatter(from + (to - from) * ease);
    if (t < 1) requestAnimationFrame(update);
  };
  requestAnimationFrame(update);
}

/** Toast notification */
function showToast(msg, type = "info") {
  let toast = document.getElementById("toast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "toast";
    toast.style.cssText = `
      position:fixed; bottom:2rem; right:2rem; z-index:9999;
      padding:0.9rem 1.5rem; border-radius:10px; font-size:0.9rem;
      font-weight:600; max-width:360px; line-height:1.4;
      box-shadow:0 8px 32px rgba(0,0,0,0.5);
      transition: opacity 0.3s, transform 0.3s;
      font-family:'DM Sans',sans-serif;
    `;
    document.body.appendChild(toast);
  }

  const colors = {
    info:  "background:#1a2015;color:#f0ede6;border:1px solid rgba(255,255,255,.1)",
    warn:  "background:#2a1f00;color:#ffaa2a;border:1px solid rgba(255,170,42,.3)",
    error: "background:#1f0a00;color:#ef9a9a;border:1px solid rgba(244,67,54,.3)",
  };

  toast.style.cssText += ";" + (colors[type] || colors.info);
  toast.textContent = msg;
  toast.style.opacity = "1";
  toast.style.transform = "translateY(0)";

  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateY(10px)";
  }, 4000);
}

/* ─────────────────────────────────────────────────────────────────────────
   KEYBOARD SHORTCUT  –  Enter submits
──────────────────────────────────────────────────────────────────────────*/
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && document.activeElement.tagName === "INPUT") {
    runPrediction();
  }
});

/* ─────────────────────────────────────────────────────────────────────────
   DEV HELPER  –  Fill form with sample data (console: fillSample())
──────────────────────────────────────────────────────────────────────────*/
window.fillSample = function () {
  Object.entries(SAMPLE_DATA).forEach(([k, v]) => {
    const el = document.getElementById(k);
    if (el) el.value = v;
  });
  console.log("[FireSense] Sample data filled:", SAMPLE_DATA);
};
