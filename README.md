# CrashFree India — Road Intelligence Dashboard

> Turn every dashcam into a road safety analyst.

Takes a dashcam video, detects violations, classifies junctions, counts vehicles, computes a **Journey Risk Score (0–10)**, and generates a one-click interactive dashboard.

---

## Quick Start

```bash
pip install -r requirements.txt
python pipeline.py --video dashcam.mp4
# Output: ./output/results.json
# Dashboard: open ./output/dashboard.html in your browser
```

That's it. One command in → one JSON + one HTML out.

---

## What It Detects

| Violation | Method | Expected Precision |
|---|---|---|
| Triple Riding | Person-motorcycle IoU overlap (≥3 persons) | ~85% |
| Helmet-less Riding | Head region analysis + fine-tuned classifier | ~78–82% |
| Mobile Phone Use | Driver region crop + phone proximity check | ~65–72% |
| Wrong-Side Driving | Optical flow direction analysis | ~55–65% |
| Signal Jumping | Traffic light HSV + intersection zone | ~45–60% |

| Junction Type | Detection Signals |
|---|---|
| T-Junction | Cross-traffic from one side |
| 4-Way/X-Junction | Traffic light + bilateral cross-traffic |
| Y-Junction | Flow direction change, no traffic light |
| Roundabout | All 4 signals + circular flow |
| Flyover/Underpass | Overhead structure + brightness drop |

---

## Architecture

```
dashcam.mp4
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  pipeline.py                                          │
│  ┌─────────────────────────────────────┐             │
│  │ YOLOv8s + ByteTrack                 │             │
│  │ vid_stride=3 (~10fps) · imgsz=640   │             │
│  └──────────┬──────────────────────────┘             │
│             │ frames_data                             │
│    ┌────────┼────────┬────────┐                      │
│    ▼        ▼        ▼        ▼                      │
│ violation  junction  vehicle  risk                    │
│ _rules.py  _heur.py  _class.  _score.                │
│    │        │        │py      │py                    │
│    └────────┼────────┼────────┘                      │
│             ▼                                         │
│     results.json + annotated frames                  │
│             │                                         │
│             ▼                                         │
│      dashboard.py → dashboard.html                   │
└──────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| Detection | YOLOv8s (COCO pretrained, 11MB) | Best accuracy/speed tradeoff |
| Tracking | ByteTrack (built into Ultralytics) | Zero extra dependencies |
| Junction | 4-signal heuristic | No labelled data needed |
| Violations | Python rule functions | Interpretable, auditable |
| Dashboard | Static HTML + Chart.js 4.4.0 CDN | Double-click to open |

**Dependencies (3 total):**
- `ultralytics>=8.0.0`
- `opencv-python>=4.8.0`
- `numpy>=1.24.0`

---

## Output Files

```
output/
├── results.json       # Complete analysis results (stable JSON schema)
├── dashboard.html     # Interactive dashboard (open in browser)
└── frames/            # Top-3 annotated PNGs per violation type
```

### Dashboard Features

- **JRS Header** — colour-coded Journey Risk Score (green/amber/red)
- **Summary Cards** — violations, junctions, vehicles, risk rating
- **Violation Doughnut** — click segment → filters event log
- **Vehicle Distribution** — horizontal bar chart (2W/LMV/HMV/Others)
- **Density Timeline** — vehicles per second over full video
- **JRS Heat Band** — 30-second windows, colour-coded, click to seek
- **Event Log** — all events sorted by timestamp, click → video seeks
- **Video Player** — HTML5 player with click-to-seek integration

---

## Journey Risk Score (JRS)

Formula:
```
JRS = v_score × 0.50 + j_score × 0.30 + t_score × 0.20

v_score = min(10, violations_per_minute × 2.0)
j_score = min(10, junction_count × 0.8)
t_score = min(10, avg_vehicle_density × 0.5)

Rating: GREEN (0–3.9) | AMBER (4.0–6.9) | RED (7.0–10.0)
```

---

## Known Limitations & Honest Disclosures

1. **Signal Jumping** — No calibrated stop line from moving dashcam. Confidence capped at 0.65. All events labeled `ESTIMATED`.
2. **Wrong-Side Driving** — Optical flow heuristic only. Lawful counter-flow near junctions/narrow lanes exists in India. All events labeled `POTENTIAL`.
3. **Helmet (Rear View)** — Accuracy drops ~18% for rear-facing riders. Confidence capped at 0.72. `view_angle` always included.
4. **ByteTrack Re-entry** — Track IDs may be re-assigned when vehicles re-enter frame. Expected ≤10% over-count.
5. **Auto-rickshaw** — Detected via aspect ratio rule (proxy). Classified as LMV.
6. **COCO vs Indian Roads** — COCO benchmark numbers do not represent Indian road accuracy. All precision estimates are from comparable published work.

---

## Video Compatibility

Requires H.264 encoded MP4. If you have H.265/HEVC:
```bash
ffmpeg -i input.mp4 -c:v libx264 converted.mp4
```

---

## License

Built for the CrashFree India · Founder's Office Round 3 submission.

sample run frames : -
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)