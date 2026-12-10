let NASA_PRESETS = {
    earth:   { label: "Earth-Like Preset", koi_prad: 1.2,  koi_period: 365.0, koi_teq: 255,  koi_model_snr: 38,  koi_impact: 0.15, koi_depth: 120 },
    jupiter: { label: "Hot Jupiter Preset", koi_prad: 13.5, koi_period: 3.5,   koi_teq: 1450, koi_model_snr: 180, koi_impact: 0.25, koi_depth: 14000 },
    binary:  { label: "Eclipsing Binary Preset", koi_prad: 24.0, koi_period: 1.8,   koi_teq: 2100, koi_model_snr: 150, koi_impact: 0.92, koi_depth: 22000 }
};

function applyPreset(key) {
    const p = NASA_PRESETS[key];
    if (!p) return;
    document.getElementById("active-preset-label").textContent = p.label || key;
    document.getElementById("koi_prad").value = Math.min(25, Math.max(0.4, p.koi_prad));
    document.getElementById("koi_period").value = Math.min(400, Math.max(0.5, p.koi_period));
    document.getElementById("koi_teq").value = Math.min(2500, Math.max(150, p.koi_teq));
    document.getElementById("koi_model_snr").value = Math.min(200, Math.max(5, p.koi_model_snr));
    document.getElementById("koi_impact").value = Math.min(0.98, Math.max(0, p.koi_impact));
    document.getElementById("koi_depth").value = Math.min(25000, Math.max(20, p.koi_depth));
    syncAndPredict();
}

function manualSliderChange() {
    document.getElementById("active-preset-label").textContent = "Custom Values";
    syncAndPredict();
}

let predictTimeout = null;
function syncAndPredict() {
    const payload = {
        koi_prad: parseFloat(document.getElementById("koi_prad").value),
        koi_period: parseFloat(document.getElementById("koi_period").value),
        koi_teq: parseFloat(document.getElementById("koi_teq").value),
        koi_model_snr: parseFloat(document.getElementById("koi_model_snr").value),
        koi_impact: parseFloat(document.getElementById("koi_impact").value),
        koi_depth: parseFloat(document.getElementById("koi_depth").value),
    };

    document.getElementById("val-prad").textContent = payload.koi_prad.toFixed(1);
    document.getElementById("val-period").textContent = payload.koi_period.toFixed(1);
    document.getElementById("val-teq").textContent = payload.koi_teq;
    document.getElementById("val-snr").textContent = payload.koi_model_snr.toFixed(0);
    document.getElementById("val-impact").textContent = payload.koi_impact.toFixed(2);
    document.getElementById("val-depth").textContent = payload.koi_depth;

    clearTimeout(predictTimeout);
    predictTimeout = setTimeout(async () => {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const data = await res.json();

        const hgbEl = document.getElementById("prob-hgb");
        hgbEl.textContent = `${data.prob_hgb}%`;
        hgbEl.className = `mono text-2xl font-bold mt-1 ${data.prob_hgb >= 50 ? "text-emerald-700" : "text-rose-700"}`;
        document.getElementById("verdict-text").textContent = data.verdict;
        document.getElementById("prob-knn").textContent = `${data.prob_knn}%`;
        document.getElementById("size-class").textContent = data.size_class;

        const habPill = document.getElementById("habitable-pill");
        habPill.classList.toggle("hidden", !data.habitable_zone);
    }, 100);
}

// 2D Animated Transit & Light-Curve Canvas
function startTransitAnimation() {
    const canvas = document.getElementById("transitCanvas");
    const ctx = canvas.getContext("2d");
    let phase = 0;

    function draw() {
        const prad = parseFloat(document.getElementById("koi_prad").value);
        const period = parseFloat(document.getElementById("koi_period").value);
        const impact = parseFloat(document.getElementById("koi_impact").value);

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Left: Host Star + Orbiting Exoplanet
        const starX = 150, starY = 110, starR = 62;
        const grad = ctx.createRadialGradient(starX, starY, 10, starX, starY, starR * 1.35);
        grad.addColorStop(0, "#fff7ed");
        grad.addColorStop(0.6, "#f97316");
        grad.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(starX, starY, starR * 1.35, 0, Math.PI * 2);
        ctx.fill();

        const speed = Math.max(0.004, 0.025 / Math.log10(period + 2));
        phase = (phase + speed) % 1;
        const planetX = 30 + phase * 240;
        const planetY = starY + impact * (starR * 0.85);
        const planetR = Math.min(26, Math.max(3, prad * 1.1));

        ctx.fillStyle = "#020617";
        ctx.beginPath();
        ctx.arc(planetX, planetY, planetR, 0, Math.PI * 2);
        ctx.fill();

        // Right: Live Photometric Light Curve
        const chartX = 320, chartY = 30, chartW = 330, chartH = 155;
        ctx.strokeStyle = "#334155";
        ctx.strokeRect(chartX, chartY, chartW, chartH);

        ctx.fillStyle = "#94a3b8";
        ctx.font = "11px monospace";
        ctx.fillText("STAR BRIGHTNESS OVER TIME (TRANSIT DIP)", chartX + 8, chartY + 16);

        ctx.beginPath();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        const dipDepth = Math.min(115, (planetR / starR) ** 2 * 550);

        for (let i = 0; i <= chartW; i += 3) {
            const t = i / chartW;
            const px = 30 + t * 240;
            const dist = Math.hypot(px - starX, planetY - starY);
            let dip = 0;
            if (dist < starR + planetR) {
                const overlap = Math.min(1, (starR + planetR - dist) / (2 * planetR));
                dip = dipDepth * overlap;
            }
            const y = chartY + 42 + dip;
            if (i === 0) ctx.moveTo(chartX + i, y);
            else ctx.lineTo(chartX + i, y);
        }
        ctx.stroke();

        const markerX = chartX + phase * chartW;
        ctx.strokeStyle = "#f97316";
        ctx.beginPath();
        ctx.moveTo(markerX, chartY);
        ctx.lineTo(markerX, chartY + chartH);
        ctx.stroke();

        requestAnimationFrame(draw);
    }
    draw();
}

// Load Person 1 & Person 2's JSON Payloads + Render Interactive Plotly Charts
async function bootstrapDashboard() {
    const res = await fetch("/api/bootstrap");
    const data = await res.json();

    if (data.presets && Object.keys(data.presets).length > 0) {
        NASA_PRESETS = data.presets;
    }

    document.getElementById("stat-total").textContent = (data.total_candidates || 0).toLocaleString();
    document.getElementById("stat-high").textContent = (data.high_conf_count || 0).toLocaleString();
    if (data.evaluation && data.evaluation.metrics) {
        document.getElementById("stat-auc").textContent = (data.evaluation.metrics.hgb_roc_auc * 100).toFixed(1) + "%";
    }

    const layoutBase = {
        paper_bgcolor: "#ffffff",
        plot_bgcolor: "#fafafa",
        font: { family: "IBM Plex Sans, sans-serif", color: "#1f2937", size: 11 },
        margin: { t: 15, r: 15, b: 45, l: 55 },
        legend: { orientation: "h", y: 1.12 }
    };

    const traces = [];
    if (data.overview && data.overview.false_positive_scatter) {
        traces.push({
            x: data.overview.false_positive_scatter.periods,
            y: data.overview.false_positive_scatter.radii,
            text: data.overview.false_positive_scatter.names,
            name: "False Alarms",
            mode: "markers",
            type: "scatter",
            marker: { size: 5, color: "rgba(148, 163, 184, 0.45)" },
            hovertemplate: "<b>%{text}</b> (False Alarm)<br>Orbit Length: %{x} days<br>Planet Size: %{y}x Earth<extra></extra>"
        });
    }
    if (data.overview && data.overview.confirmed_scatter) {
        traces.push({
            x: data.overview.confirmed_scatter.periods,
            y: data.overview.confirmed_scatter.radii,
            text: data.overview.confirmed_scatter.names,
            name: "Confirmed Planets",
            mode: "markers",
            type: "scatter",
            marker: { size: 6, color: "#0284c7" },
            hovertemplate: "<b>%{text}</b> (Confirmed Planet)<br>Orbit Length: %{x} days<br>Planet Size: %{y}x Earth<extra></extra>"
        });
    }
    traces.push({
        x: data.candidate_scatter.periods,
        y: data.candidate_scatter.radii,
        text: data.candidate_scatter.names,
        name: "Unconfirmed Signals",
        mode: "markers",
        type: "scatter",
        marker: { size: 6, color: "#d97706" },
        hovertemplate: "<b>%{text}</b> (Unconfirmed)<br>Orbit Length: %{x} days<br>Planet Size: %{y}x Earth<extra></extra>"
    });

    Plotly.newPlot("scatter-plot", traces, {
        ...layoutBase,
        xaxis: { type: "log", title: "Orbit Length (Days per Year)", gridcolor: "#e5e7eb" },
        yaxis: { type: "log", title: "Planet Size (Earth = 1)", gridcolor: "#e5e7eb" }
    }, { responsive: true });

    Plotly.newPlot("hist-plot", [{
        x: data.all_candidate_probs,
        type: "histogram",
        xbins: { start: 0, end: 100, size: 10 },
        marker: { color: "#d97706", line: { color: "#ffffff", width: 1.5 } },
        hovertemplate: "Planet Chance: %{x}%<br>Signals: %{y}<extra></extra>"
    }], {
        ...layoutBase,
        xaxis: { title: "Chance of Being a Real Planet (%)", gridcolor: "#e5e7eb" },
        yaxis: { title: "Number of Unconfirmed Signals", gridcolor: "#e5e7eb" }
    }, { responsive: true });

    // Start with the authentic NASA Earth-Like preset loaded
    applyPreset("earth");
}

// Initialize Dashboard
startTransitAnimation();
bootstrapDashboard();
