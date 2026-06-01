"""
CrashFree India — Dashboard Generator
=======================================
Generates a standalone dashboard.html that opens with a double-click.
No server, no framework, no build step.

Features:
    - JRS header with colour coding
    - 4 summary cards
    - Doughnut chart (violations) with click-to-filter
    - Horizontal bar chart (vehicle categories)
    - Density timeline + JRS heat-band
    - Unified event log with click-to-seek
    - HTML5 video player
    - JSON file loader fallback
"""

import json
import os


def generate_dashboard(results, output_path):
    """
    Generate a standalone dashboard.html file from results dict.
    
    Args:
        results: complete results dict (same structure as results.json)
        output_path: path to write dashboard.html
    """
    results_json = json.dumps(results, indent=2, ensure_ascii=False)

    html = _build_html(results_json)

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def _build_html(results_json_str):
    """Build the complete HTML string."""
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="description" content="CrashFree India Road Intelligence Dashboard — Dashcam violation analysis, junction detection, and Journey Risk Score visualization.">
<title>CrashFree India — Road Intelligence Dashboard</title>
<style>
{_get_css()}
</style>
</head>
<body>
<div id="loading-overlay">
    <div class="spinner"></div>
    <p>Loading results.json...</p>
</div>

<header id="dashboard-header">
    <div class="header-left">
        <div class="jrs-display">
            <span class="jrs-label">Journey Risk Score</span>
            <span id="jrs-number" class="jrs-number">—</span>
        </div>
    </div>
    <div class="header-right">
        <div class="header-meta">
            <span id="header-filename" class="meta-item">—</span>
            <span id="header-duration" class="meta-item">—</span>
            <span id="header-fps" class="meta-item">—</span>
        </div>
        <label class="json-loader">
            Load JSON
            <input type="file" id="json-file-input" accept=".json">
        </label>
    </div>
</header>

<main>
    <section class="summary-cards" id="summary-cards">
        <div class="card" id="card-violations">
            <div class="card-value" id="total-violations">0</div>
            <div class="card-label">Total Violations</div>
        </div>
        <div class="card" id="card-junctions">
            <div class="card-value" id="total-junctions">0</div>
            <div class="card-label">Total Junctions</div>
        </div>
        <div class="card" id="card-vehicles">
            <div class="card-value" id="total-vehicles">0</div>
            <div class="card-label">Unique Vehicles</div>
        </div>
        <div class="card" id="card-jrs-badge">
            <div class="card-value" id="jrs-badge">—</div>
            <div class="card-label">Risk Rating</div>
        </div>
    </section>

    <section class="charts-row">
        <div class="chart-container" id="violation-chart-container">
            <h2>Violation Breakdown</h2>
            <canvas id="violation-chart"></canvas>
            <p class="chart-hint">Click a segment to filter event log</p>
        </div>
        <div class="chart-container" id="vehicle-chart-container">
            <h2>Vehicle Distribution</h2>
            <canvas id="vehicle-chart"></canvas>
        </div>
    </section>

    <section class="density-section">
        <div class="chart-container full-width" id="density-chart-container">
            <h2>Traffic Density Timeline</h2>
            <canvas id="density-chart"></canvas>
        </div>
        <div class="heatband-container" id="heatband-container">
            <h2>JRS Heat Band <span class="heatband-subtitle">(30-second windows)</span></h2>
            <div id="heatband" class="heatband"></div>
        </div>
    </section>

    <section class="event-log-section">
        <div class="event-log-header">
            <h2>Event Log</h2>
            <button id="clear-filter-btn" class="clear-filter-btn" style="display:none;">Clear Filter ✕</button>
        </div>
        <div class="table-wrapper">
            <table id="event-log-table">
                <thead>
                    <tr>
                        <th>Event Type</th>
                        <th>Timestamp</th>
                        <th>Confidence</th>
                        <th>Flags</th>
                    </tr>
                </thead>
                <tbody id="event-log-body">
                </tbody>
            </table>
        </div>
    </section>

    <section class="video-section" id="video-section">
        <h2>Dashcam Video</h2>
        <p class="video-instruction">Place your dashcam video in this folder named <strong>dashcam_sample.mp4</strong></p>
        <div class="video-wrapper">
            <video id="dashcam-video" controls preload="metadata">
                <source src="dashcam_sample.mp4" type="video/mp4">
            </video>
            <div id="video-placeholder" class="video-placeholder" style="display:none;">
                <div class="placeholder-icon">🎬</div>
                <p>Video file not found.</p>
                <p>Place your dashcam video in the same folder as this dashboard,<br>named <strong>dashcam_sample.mp4</strong></p>
            </div>
        </div>
    </section>
</main>

<footer>
    <p>CrashFree India — Road Intelligence Dashboard · Built with YOLOv8s + ByteTrack</p>
</footer>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script>
{_get_js(results_json_str)}
</script>
</body>
</html>'''


def _get_css():
    """Return the complete CSS for the dashboard."""
    return '''
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#f4f6f9;color:#1a1a2e;line-height:1.5}

/* Loading overlay */
#loading-overlay{position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(11,20,55,0.95);display:flex;flex-direction:column;align-items:center;justify-content:center;z-index:9999;color:#fff;font-size:1.1rem;transition:opacity 0.4s}
#loading-overlay.hidden{opacity:0;pointer-events:none}
.spinner{width:48px;height:48px;border:4px solid rgba(255,255,255,0.2);border-top-color:#10B981;border-radius:50%;animation:spin 0.8s linear infinite;margin-bottom:16px}
@keyframes spin{to{transform:rotate(360deg)}}

/* Header */
header{background:#0B1437;color:#fff;padding:18px 32px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
.header-left{display:flex;align-items:center;gap:24px}
.jrs-display{display:flex;flex-direction:column;align-items:flex-start}
.jrs-label{font-size:0.75rem;text-transform:uppercase;letter-spacing:1.5px;opacity:0.7}
.jrs-number{font-size:3rem;font-weight:800;line-height:1;transition:color 0.3s}
.header-right{display:flex;align-items:center;gap:20px}
.header-meta{display:flex;gap:16px;font-size:0.85rem;opacity:0.8}
.meta-item{white-space:nowrap}

/* JSON loader */
.json-loader{background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.2);padding:6px 14px;border-radius:6px;cursor:pointer;font-size:0.8rem;color:#fff;transition:background 0.2s}
.json-loader:hover{background:rgba(255,255,255,0.2)}
.json-loader input{display:none}

/* Main */
main{max-width:1400px;margin:0 auto;padding:24px 20px}

/* Summary cards */
.summary-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:28px}
.card{background:#fff;border-radius:10px;padding:20px 24px;text-align:center;box-shadow:0 1px 4px rgba(0,0,0,0.06);transition:transform 0.15s,box-shadow 0.15s}
.card:hover{transform:translateY(-2px);box-shadow:0 4px 12px rgba(0,0,0,0.1)}
.card-value{font-size:2.2rem;font-weight:700;color:#0B1437}
.card-label{font-size:0.82rem;color:#6b7280;margin-top:4px;text-transform:uppercase;letter-spacing:0.5px}

/* Charts */
.charts-row{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:28px}
.chart-container{background:#fff;border-radius:10px;padding:24px;box-shadow:0 1px 4px rgba(0,0,0,0.06)}
.chart-container h2{font-size:1rem;font-weight:600;margin-bottom:16px;color:#0B1437}
.chart-container.full-width{grid-column:1/-1}
.chart-hint{font-size:0.75rem;color:#9ca3af;text-align:center;margin-top:8px}

/* Density section */
.density-section{margin-bottom:28px}
.density-section .chart-container{margin-bottom:16px}

/* Heatband */
.heatband-container{background:#fff;border-radius:10px;padding:20px 24px;box-shadow:0 1px 4px rgba(0,0,0,0.06)}
.heatband-container h2{font-size:1rem;font-weight:600;margin-bottom:12px;color:#0B1437}
.heatband-subtitle{font-weight:400;font-size:0.8rem;color:#9ca3af}
.heatband{display:flex;gap:3px;min-height:36px;border-radius:6px;overflow:hidden}
.heatband-block{flex:1;min-width:20px;border-radius:4px;cursor:pointer;position:relative;transition:transform 0.15s,opacity 0.15s}
.heatband-block:hover{transform:scaleY(1.25);opacity:0.85}
.heatband-block .tooltip{display:none;position:absolute;bottom:calc(100% + 6px);left:50%;transform:translateX(-50%);background:#0B1437;color:#fff;padding:4px 10px;border-radius:4px;font-size:0.75rem;white-space:nowrap;z-index:10}
.heatband-block:hover .tooltip{display:block}

/* Event log */
.event-log-section{margin-bottom:28px}
.event-log-header{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.event-log-header h2{font-size:1rem;font-weight:600;color:#0B1437}
.clear-filter-btn{background:#EF4444;color:#fff;border:none;padding:5px 14px;border-radius:5px;font-size:0.8rem;cursor:pointer;transition:background 0.2s}
.clear-filter-btn:hover{background:#dc2626}
.table-wrapper{background:#fff;border-radius:10px;box-shadow:0 1px 4px rgba(0,0,0,0.06);overflow-x:auto;max-height:420px;overflow-y:auto}
table{width:100%;border-collapse:collapse}
thead{position:sticky;top:0;z-index:2}
th{background:#0B1437;color:#fff;padding:10px 16px;text-align:left;font-size:0.82rem;font-weight:600;text-transform:uppercase;letter-spacing:0.5px}
td{padding:10px 16px;border-bottom:1px solid #f0f0f0;font-size:0.88rem}
tbody tr{cursor:pointer;transition:background 0.15s}
tbody tr:hover{background:#eef2ff}
tbody tr.highlighted{background:#fef3c7}
tbody tr.dimmed{opacity:0.4}

/* Badges */
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:0.72rem;font-weight:600;text-transform:uppercase;letter-spacing:0.5px}
.badge-estimated{background:#FEF3C7;color:#B45309}
.badge-top3{background:#D1FAE5;color:#065F46}
.badge-violation{background:#FEE2E2;color:#991B1B}
.badge-junction{background:#DBEAFE;color:#1E40AF}
.badge-green{background:#D1FAE5;color:#065F46}
.badge-amber{background:#FEF3C7;color:#B45309}
.badge-red{background:#FEE2E2;color:#991B1B}
.badge-none{background:#F3F4F6;color:#6B7280}

/* Video section */
.video-section{margin-bottom:28px}
.video-section h2{font-size:1rem;font-weight:600;color:#0B1437;margin-bottom:8px}
.video-instruction{font-size:0.85rem;color:#6b7280;margin-bottom:12px}
.video-wrapper{background:#000;border-radius:10px;overflow:hidden;position:relative}
video{width:100%;display:block;max-height:480px;background:#000}
.video-placeholder{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:60px 20px;color:#9ca3af;text-align:center}
.placeholder-icon{font-size:3rem;margin-bottom:12px}

/* Footer */
footer{text-align:center;padding:20px;color:#9ca3af;font-size:0.8rem;border-top:1px solid #e5e7eb}

/* Responsive */
@media(max-width:768px){
    .summary-cards{grid-template-columns:repeat(2,1fr)}
    .charts-row{grid-template-columns:1fr}
    header{padding:14px 16px}
    .jrs-number{font-size:2.2rem}
    main{padding:16px 12px}
}
'''


def _get_js(results_json_str):
    """Return the complete JavaScript for the dashboard."""
    return '''
// =========================================================================
// CrashFree India Dashboard — JavaScript
// =========================================================================

let DATA = null;
let violationChart = null;
let vehicleChart = null;
let densityChart = null;
let activeFilter = null;

// -------------------------------------------------------------------------
// Initialization
// -------------------------------------------------------------------------

(function init() {
    const video = document.getElementById('dashcam-video');
    video.addEventListener('error', function() {
        video.style.display = 'none';
        document.getElementById('video-placeholder').style.display = 'flex';
    });

    // Try embedded data first
    try {
        const embeddedData = ''' + results_json_str + ''';
        if (embeddedData && embeddedData.summary) {
            DATA = embeddedData;
            renderDashboard(DATA);
            return;
        }
    } catch(e) {}

    // Try fetch
    fetch('./results.json')
        .then(r => { if(!r.ok) throw new Error(r.status); return r.json(); })
        .then(data => { DATA = data; renderDashboard(DATA); })
        .catch(() => {
            document.getElementById('loading-overlay').innerHTML =
                '<p style="color:#fff;font-size:1.1rem;">Could not load results.json.<br>Use the "Load JSON" button in the header.</p>';
        });

    // JSON file loader
    document.getElementById('json-file-input').addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = function(ev) {
            try {
                DATA = JSON.parse(ev.target.result);
                renderDashboard(DATA);
            } catch(err) {
                alert('Invalid JSON file: ' + err.message);
            }
        };
        reader.readAsText(file);
    });

    document.getElementById('clear-filter-btn').addEventListener('click', clearFilter);
})();

// -------------------------------------------------------------------------
// Render everything
// -------------------------------------------------------------------------

function renderDashboard(data) {
    document.getElementById('loading-overlay').classList.add('hidden');

    renderHeader(data);
    renderSummaryCards(data);
    renderViolationChart(data);
    renderVehicleChart(data);
    renderDensityChart(data);
    renderHeatband(data);
    renderEventLog(data);
}

// -------------------------------------------------------------------------
// Header
// -------------------------------------------------------------------------

function renderHeader(data) {
    const jrs = data.summary.journey_risk_score;
    const rating = data.summary.jrs_rating;
    const el = document.getElementById('jrs-number');
    el.textContent = jrs.toFixed(1);

    const colors = { green: '#10B981', amber: '#F59E0B', red: '#EF4444' };
    el.style.color = colors[rating] || '#fff';

    document.getElementById('header-filename').textContent = data.video_meta.filename || '—';
    const dur = data.video_meta.duration_seconds || 0;
    const mm = Math.floor(dur / 60);
    const ss = Math.floor(dur % 60);
    document.getElementById('header-duration').textContent = mm + 'm ' + ss + 's';
    document.getElementById('header-fps').textContent = (data.video_meta.processed_fps || 0) + ' fps';
}

// -------------------------------------------------------------------------
// Summary cards
// -------------------------------------------------------------------------

function renderSummaryCards(data) {
    document.getElementById('total-violations').textContent = data.summary.total_violations;
    document.getElementById('total-junctions').textContent = data.summary.total_junctions;
    document.getElementById('total-vehicles').textContent = data.summary.total_unique_vehicles;

    const badge = document.getElementById('jrs-badge');
    const rating = data.summary.jrs_rating;
    badge.textContent = rating.toUpperCase();
    badge.className = 'card-value badge badge-' + rating;
}

// -------------------------------------------------------------------------
// Violation Doughnut Chart
// -------------------------------------------------------------------------

function renderViolationChart(data) {
    const ctx = document.getElementById('violation-chart').getContext('2d');
    const violations = data.violations || [];

    const labels = violations.map(v => formatViolationType(v.type));
    const counts = violations.map(v => v.count);
    const bgColors = ['#EF4444','#F59E0B','#8B5CF6','#06B6D4','#EC4899'];

    if (violationChart) violationChart.destroy();

    violationChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: counts,
                backgroundColor: bgColors.slice(0, labels.length),
                borderWidth: 2,
                borderColor: '#fff',
                hoverOffset: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { position: 'bottom', labels: { padding: 16, usePointStyle: true, pointStyle: 'circle' } }
            },
            onClick: function(e, elements) {
                if (elements.length > 0) {
                    const idx = elements[0].index;
                    const vType = violations[idx].type;
                    setFilter(vType);
                }
            }
        }
    });
}

// -------------------------------------------------------------------------
// Vehicle Bar Chart
// -------------------------------------------------------------------------

function renderVehicleChart(data) {
    const ctx = document.getElementById('vehicle-chart').getContext('2d');
    const cats = data.vehicles.categories || {};
    const labels = Object.keys(cats);
    const counts = labels.map(k => cats[k].count);
    const pcts = labels.map(k => cats[k].pct);

    if (vehicleChart) vehicleChart.destroy();

    vehicleChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Count',
                data: counts,
                backgroundColor: ['#3B82F6','#10B981','#F59E0B','#8B5CF6'],
                borderRadius: 6,
                barPercentage: 0.6
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(ctx) {
                            return ctx.raw + ' vehicles (' + pcts[ctx.dataIndex] + '%)';
                        }
                    }
                }
            },
            scales: {
                x: { grid: { color: '#f0f0f0' }, ticks: { stepSize: 1 } },
                y: { grid: { display: false } }
            }
        }
    });
}

// -------------------------------------------------------------------------
// Density Timeline
// -------------------------------------------------------------------------

function renderDensityChart(data) {
    const ctx = document.getElementById('density-chart').getContext('2d');
    const density = data.vehicles.density_over_time || [];

    const labels = density.map(d => d.timestamp);
    const values = density.map(d => d.active_vehicles);

    // Show every Nth label to avoid overcrowding
    const step = Math.max(1, Math.floor(labels.length / 30));

    if (densityChart) densityChart.destroy();

    densityChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Active Vehicles',
                data: values,
                borderColor: '#3B82F6',
                backgroundColor: 'rgba(59,130,246,0.08)',
                fill: true,
                tension: 0.3,
                pointRadius: 0,
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        title: function(items) { return 'Time: ' + items[0].label; },
                        label: function(ctx) { return ctx.raw + ' vehicles'; }
                    }
                }
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: {
                        maxTicksLimit: 20,
                        callback: function(val, idx) { return idx % step === 0 ? this.getLabelForValue(val) : ''; }
                    }
                },
                y: { grid: { color: '#f0f0f0' }, beginAtZero: true, title: { display: true, text: 'Vehicles' } }
            }
        }
    });
}

// -------------------------------------------------------------------------
// JRS Heat Band
// -------------------------------------------------------------------------

function renderHeatband(data) {
    const container = document.getElementById('heatband');
    container.innerHTML = '';
    const windows = data.jrs_windows || [];

    if (windows.length === 0) {
        container.innerHTML = '<p style="color:#9ca3af;font-size:0.85rem;padding:8px;">No JRS windows available.</p>';
        return;
    }

    const colors = { green: '#10B981', amber: '#F59E0B', red: '#EF4444' };

    windows.forEach(function(w) {
        const block = document.createElement('div');
        block.className = 'heatband-block';
        block.style.backgroundColor = colors[w.rating] || '#9ca3af';

        const tooltip = document.createElement('span');
        tooltip.className = 'tooltip';
        tooltip.textContent = w.window_start + ' — JRS: ' + w.jrs.toFixed(1) + ' (' + w.rating + ')';
        block.appendChild(tooltip);

        block.addEventListener('click', function() {
            seekVideo(w.window_start_sec || 0);
        });

        container.appendChild(block);
    });
}

// -------------------------------------------------------------------------
// Event Log
// -------------------------------------------------------------------------

function renderEventLog(data) {
    const tbody = document.getElementById('event-log-body');
    tbody.innerHTML = '';

    const events = [];

    // Add violations
    (data.violations || []).forEach(function(v) {
        if (v.instances.length === 0) {
            events.push({
                eventType: formatViolationType(v.type),
                rawType: v.type,
                timestamp: '—',
                timestampSec: -1,
                confidence: '—',
                flags: v.metadata_note || 'None detected',
                isViolation: true,
                isNone: true,
                estimationQuality: v.estimation_quality
            });
            return;
        }
        v.instances.forEach(function(inst) {
            const flags = [];
            if (v.estimation_quality === 'low') flags.push('<span class="badge badge-estimated">ESTIMATED</span>');
            if (inst.top3_flag) flags.push('<span class="badge badge-top3">TOP-3</span>');
            if (inst.label === 'POTENTIAL') flags.push('<span class="badge badge-estimated">POTENTIAL</span>');
            if (inst.view_angle) flags.push('<span class="badge badge-none">' + inst.view_angle + '</span>');

            events.push({
                eventType: formatViolationType(v.type),
                rawType: v.type,
                timestamp: inst.timestamp,
                timestampSec: inst.timestamp_sec || 0,
                confidence: (inst.confidence * 100).toFixed(1) + '%',
                flags: flags.join(' ') || '—',
                isViolation: true,
                isNone: false,
                estimationQuality: v.estimation_quality
            });
        });
    });

    // Add junctions
    (data.junctions || []).forEach(function(j) {
        events.push({
            eventType: j.type,
            rawType: 'junction',
            timestamp: j.timestamp,
            timestampSec: j.timestamp_sec || 0,
            confidence: (j.confidence * 100).toFixed(1) + '%',
            flags: '<span class="badge badge-junction">JUNCTION</span> ' +
                   (j.detection_signals || []).join(', '),
            isViolation: false,
            isNone: false
        });
    });

    // Sort by timestamp (ascending)
    events.sort(function(a, b) { return a.timestampSec - b.timestampSec; });

    if (events.length === 0) {
        const tr = document.createElement('tr');
        tr.innerHTML = '<td colspan="4" style="text-align:center;color:#9ca3af;padding:24px;">No events detected.</td>';
        tbody.appendChild(tr);
        return;
    }

    events.forEach(function(ev) {
        const tr = document.createElement('tr');
        tr.dataset.type = ev.rawType;

        const typeBadge = ev.isViolation
            ? '<span class="badge badge-violation">' + ev.eventType + '</span>'
            : '<span class="badge badge-junction">' + ev.eventType + '</span>';

        tr.innerHTML =
            '<td>' + typeBadge + '</td>' +
            '<td>' + ev.timestamp + '</td>' +
            '<td>' + ev.confidence + '</td>' +
            '<td>' + ev.flags + '</td>';

        if (!ev.isNone && ev.timestampSec >= 0) {
            tr.addEventListener('click', function() { seekVideo(ev.timestampSec); });
        }

        tbody.appendChild(tr);
    });
}

// -------------------------------------------------------------------------
// Filter (from doughnut chart click)
// -------------------------------------------------------------------------

function setFilter(violationType) {
    activeFilter = violationType;
    document.getElementById('clear-filter-btn').style.display = 'inline-block';

    const rows = document.querySelectorAll('#event-log-body tr');
    rows.forEach(function(row) {
        if (row.dataset.type === violationType) {
            row.classList.add('highlighted');
            row.classList.remove('dimmed');
        } else {
            row.classList.add('dimmed');
            row.classList.remove('highlighted');
        }
    });
}

function clearFilter() {
    activeFilter = null;
    document.getElementById('clear-filter-btn').style.display = 'none';
    const rows = document.querySelectorAll('#event-log-body tr');
    rows.forEach(function(row) {
        row.classList.remove('highlighted', 'dimmed');
    });
}

// -------------------------------------------------------------------------
// Video seek
// -------------------------------------------------------------------------

function seekVideo(seconds) {
    const video = document.getElementById('dashcam-video');
    if (video && !video.error) {
        video.currentTime = seconds;
        video.scrollIntoView({ behavior: 'smooth', block: 'center' });
        if (video.paused) {
            video.play().catch(function() {});
        }
    }
}

// -------------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------------

function formatViolationType(type) {
    const map = {
        'triple_riding': 'Triple Riding',
        'helmet_less': 'Helmet-less',
        'phone_use': 'Phone Use',
        'wrong_side': 'Wrong Side',
        'signal_jumping': 'Signal Jumping'
    };
    return map[type] || type;
}
'''


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python dashboard.py results.json [output.html]")
        sys.exit(1)

    with open(sys.argv[1], "r") as f:
        data = json.load(f)

    out = sys.argv[2] if len(sys.argv) > 2 else "output/dashboard.html"
    generate_dashboard(data, out)
    print(f"Dashboard written to {out}")
