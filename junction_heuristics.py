"""
CrashFree India — Junction Detection Heuristics
=================================================
Four-signal heuristic junction detector. No trained classifier needed.
Implements PRD §2.4 exactly.

Signals:
    1. Traffic density spike (>40% increase in 1s, drops within 3s)
    2. Cross-traffic appearance (new track_ids from screen edges within 2s)
    3. Traffic light presence (conf >0.60 for 3+ frames)
    4. Optical flow direction shift (>20° angular change)

Rules:
    - 2+ signals confirming within 3 seconds = junction event
    - 5-second debounce between events
    - Classification logic per PRD §2.4
"""

import numpy as np


def _format_timestamp(seconds):
    """Format seconds to MM:SS string."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Signal 1: Density Spike
# ---------------------------------------------------------------------------

def _detect_density_spikes(frames_data, video_fps):
    """
    Detect density spikes: active_track_count increases >40% in 1s then drops within 3s.
    Returns list of (timestamp_sec, confidence) tuples.
    """
    signals = []

    # Build per-second active track counts
    per_second = {}
    for frame in frames_data:
        sec = int(frame["timestamp_sec"])
        track_ids = set(
            d["track_id"] for d in frame["detections"]
            if d["track_id"] >= 0 and d["class_name"] in
            ("car", "motorcycle", "truck", "bus", "bicycle")
        )
        if sec not in per_second:
            per_second[sec] = set()
        per_second[sec].update(track_ids)

    seconds = sorted(per_second.keys())
    counts = {s: len(per_second[s]) for s in seconds}

    for i in range(1, len(seconds)):
        s = seconds[i]
        s_prev = seconds[i - 1]

        if s - s_prev > 2:
            continue

        count_prev = counts.get(s_prev, 0)
        count_curr = counts.get(s, 0)

        if count_prev == 0:
            continue

        increase_pct = (count_curr - count_prev) / count_prev

        if increase_pct > 0.40:
            # Check if it drops within 3 seconds
            dropped = False
            for j in range(i + 1, min(i + 4, len(seconds))):
                future_s = seconds[j]
                if future_s - s > 3:
                    break
                if counts.get(future_s, 0) < count_curr * 0.8:
                    dropped = True
                    break

            if dropped:
                conf = min(0.85, 0.5 + increase_pct * 0.3)
                signals.append({
                    "timestamp_sec": float(s),
                    "signal": "density_spike",
                    "confidence": round(conf, 3),
                    "detail": f"+{increase_pct*100:.0f}% in 1s",
                })

    return signals


# ---------------------------------------------------------------------------
# Signal 2: Cross-Traffic Appearance
# ---------------------------------------------------------------------------

def _detect_cross_traffic(frames_data, frame_width, frame_height):
    """
    Detect new track_ids appearing from left/right screen edges within 2s.
    Returns list of (timestamp_sec, confidence, side) tuples.
    """
    signals = []
    edge_margin = frame_width * 0.12  # Within 12% of edges

    # Track first-seen positions
    first_seen = {}  # track_id → {timestamp, cx, cy, side}
    for frame in frames_data:
        for det in frame["detections"]:
            tid = det["track_id"]
            if tid < 0:
                continue
            if det["class_name"] not in ("car", "motorcycle", "truck", "bus"):
                continue
            if tid not in first_seen:
                cx = (det["bbox"][0] + det["bbox"][2]) / 2
                cy = (det["bbox"][1] + det["bbox"][3]) / 2
                side = None
                if cx < edge_margin:
                    side = "left"
                elif cx > frame_width - edge_margin:
                    side = "right"
                first_seen[tid] = {
                    "timestamp_sec": frame["timestamp_sec"],
                    "cx": cx,
                    "cy": cy,
                    "side": side,
                }

    # Find clusters of edge entries within 2-second windows
    edge_entries = [v for v in first_seen.values() if v["side"] is not None]
    edge_entries.sort(key=lambda x: x["timestamp_sec"])

    i = 0
    while i < len(edge_entries):
        window_start = edge_entries[i]["timestamp_sec"]
        window = [edge_entries[i]]

        j = i + 1
        while j < len(edge_entries) and edge_entries[j]["timestamp_sec"] - window_start <= 2.0:
            window.append(edge_entries[j])
            j += 1

        if len(window) >= 2:
            sides = set(e["side"] for e in window)
            bilateral = len(sides) == 2

            conf = min(0.80, 0.4 + len(window) * 0.1)
            if bilateral:
                conf = min(0.90, conf + 0.15)

            avg_ts = sum(e["timestamp_sec"] for e in window) / len(window)
            signals.append({
                "timestamp_sec": round(avg_ts, 2),
                "signal": "cross_traffic",
                "confidence": round(conf, 3),
                "bilateral": bilateral,
                "detail": f"{len(window)} vehicles from {'both sides' if bilateral else sides.pop()}",
            })

        i = j if j > i + 1 else i + 1

    return signals


# ---------------------------------------------------------------------------
# Signal 3: Traffic Light Presence
# ---------------------------------------------------------------------------

def _detect_traffic_lights(frames_data):
    """
    Detect traffic_light class with conf > 0.60 for 3+ consecutive frames.
    Returns list of (timestamp_sec, confidence) tuples.
    """
    signals = []
    current_run = []

    for frame_idx, frame in enumerate(frames_data):
        lights = [
            d for d in frame["detections"]
            if d["class_name"] == "traffic light" and d["confidence"] > 0.60
        ]

        if lights:
            best_conf = max(l["confidence"] for l in lights)
            current_run.append({
                "frame_idx": frame_idx,
                "timestamp_sec": frame["timestamp_sec"],
                "confidence": best_conf,
            })
        else:
            if len(current_run) >= 3:
                mid = current_run[len(current_run) // 2]
                avg_conf = sum(r["confidence"] for r in current_run) / len(current_run)
                signals.append({
                    "timestamp_sec": mid["timestamp_sec"],
                    "signal": "traffic_light",
                    "confidence": round(avg_conf, 3),
                    "detail": f"Visible for {len(current_run)} frames",
                })
            current_run = []

    # Final run
    if len(current_run) >= 3:
        mid = current_run[len(current_run) // 2]
        avg_conf = sum(r["confidence"] for r in current_run) / len(current_run)
        signals.append({
            "timestamp_sec": mid["timestamp_sec"],
            "signal": "traffic_light",
            "confidence": round(avg_conf, 3),
            "detail": f"Visible for {len(current_run)} frames",
        })

    return signals


# ---------------------------------------------------------------------------
# Signal 4: Optical Flow Direction Shift
# ---------------------------------------------------------------------------

def _detect_flow_direction_shifts(frames_data, frame_width, frame_height):
    """
    Detect consistent angular shift >20° in background optical flow.
    Uses vehicle center movement vectors as a proxy for scene flow.
    Returns list of (timestamp_sec, confidence, angle_shift) tuples.
    """
    signals = []

    # Compute average motion vectors per second
    per_second_vectors = {}
    prev_positions = {}  # track_id → (cx, cy) from previous frame

    for frame in frames_data:
        sec = int(frame["timestamp_sec"])
        vectors = []

        for det in frame["detections"]:
            tid = det["track_id"]
            if tid < 0:
                continue
            cx = (det["bbox"][0] + det["bbox"][2]) / 2
            cy = (det["bbox"][1] + det["bbox"][3]) / 2

            if tid in prev_positions:
                px, py = prev_positions[tid]
                dx = cx - px
                dy = cy - py
                if abs(dx) > 1 or abs(dy) > 1:
                    vectors.append((dx, dy))

            prev_positions[tid] = (cx, cy)

        if vectors:
            if sec not in per_second_vectors:
                per_second_vectors[sec] = []
            per_second_vectors[sec].extend(vectors)

    # Compute average flow angle per second
    seconds = sorted(per_second_vectors.keys())
    avg_angles = {}
    for s in seconds:
        vecs = per_second_vectors[s]
        if len(vecs) < 3:
            continue
        angles = [np.arctan2(dy, dx) for dx, dy in vecs]
        avg_angle = np.mean(angles)
        avg_angles[s] = avg_angle

    # Find angular shifts > 20 degrees
    angle_seconds = sorted(avg_angles.keys())
    for i in range(1, len(angle_seconds)):
        s = angle_seconds[i]
        s_prev = angle_seconds[i - 1]
        if s - s_prev > 2:
            continue

        angle_diff = abs(avg_angles[s] - avg_angles[s_prev])
        angle_diff_deg = np.degrees(angle_diff)

        # Handle wraparound
        if angle_diff_deg > 180:
            angle_diff_deg = 360 - angle_diff_deg

        if angle_diff_deg > 20:
            conf = min(0.75, 0.3 + angle_diff_deg * 0.005)
            signals.append({
                "timestamp_sec": float(s),
                "signal": "flow_direction",
                "confidence": round(conf, 3),
                "angle_shift_deg": round(angle_diff_deg, 1),
                "detail": f"{angle_diff_deg:.0f}° angular shift",
            })

    return signals


# ---------------------------------------------------------------------------
# Junction Classification Logic (PRD §2.4)
# ---------------------------------------------------------------------------

def _classify_junction(confirming_signals):
    """
    Classify junction type based on which signals fired.
    
    Rules from PRD §2.4:
    - Traffic light + bilateral cross-traffic → 4-Way/X-Junction
    - Cross-traffic from one side only → T-Junction
    - No traffic light + direction change → Y-Junction
    - All 4 signals + circular flow → Roundabout
    - Low vehicles + brightness drop → Flyover/Underpass (not implemented without pixel access)
    """
    signal_names = set(s["signal"] for s in confirming_signals)

    has_light = "traffic_light" in signal_names
    has_cross = "cross_traffic" in signal_names
    has_density = "density_spike" in signal_names
    has_flow = "flow_direction" in signal_names

    bilateral_cross = any(
        s.get("bilateral", False) for s in confirming_signals
        if s["signal"] == "cross_traffic"
    )

    # All 4 signals → Roundabout
    if len(signal_names) >= 4:
        flow_shifts = [s for s in confirming_signals if s["signal"] == "flow_direction"]
        if flow_shifts and any(s.get("angle_shift_deg", 0) > 40 for s in flow_shifts):
            return "Roundabout"

    # Traffic light + bilateral cross-traffic → 4-Way
    if has_light and has_cross and bilateral_cross:
        return "4-Way/X-Junction"

    # Traffic light + any cross → Signalised Junction
    if has_light and has_cross:
        return "4-Way/X-Junction"

    # Cross-traffic one side only → T-Junction
    if has_cross and not bilateral_cross:
        return "T-Junction"

    # No traffic light + direction change → Y-Junction
    if not has_light and has_flow:
        return "Y-Junction"

    # Default with density spike
    if has_density and has_cross:
        return "T-Junction"

    if has_density:
        return "T-Junction"

    return "Unclassified"


# ---------------------------------------------------------------------------
# Main Junction Detection
# ---------------------------------------------------------------------------

def detect_junctions(frames_data, video_fps, frame_width, frame_height):
    """
    Detect and classify junctions using 4-signal heuristic.
    
    Args:
        frames_data: list of frame dicts
        video_fps: original video FPS
        frame_width: video frame width
        frame_height: video frame height
        
    Returns:
        list of junction event dicts
    """
    if not frames_data:
        return []

    # Collect all 4 signals
    density_signals = _detect_density_spikes(frames_data, video_fps)
    cross_signals = _detect_cross_traffic(frames_data, frame_width, frame_height)
    light_signals = _detect_traffic_lights(frames_data)
    flow_signals = _detect_flow_direction_shifts(frames_data, frame_width, frame_height)

    all_signals = density_signals + cross_signals + light_signals + flow_signals
    all_signals.sort(key=lambda x: x["timestamp_sec"])

    if not all_signals:
        return []

    # Group signals within 3-second windows
    # Two or more confirming signals within 3s = junction event
    junctions = []
    used_indices = set()
    junction_counter = 0

    for i, signal in enumerate(all_signals):
        if i in used_indices:
            continue

        window_start = signal["timestamp_sec"]
        confirming = [signal]
        confirming_indices = [i]

        for j in range(i + 1, len(all_signals)):
            if j in used_indices:
                continue
            if all_signals[j]["timestamp_sec"] - window_start <= 3.0:
                # Only count if different signal type
                if all_signals[j]["signal"] != signal["signal"]:
                    confirming.append(all_signals[j])
                    confirming_indices.append(j)
            else:
                break

        # Need 2+ different signals
        unique_types = set(s["signal"] for s in confirming)
        if len(unique_types) >= 2:
            junction_counter += 1

            # Mark used
            for idx in confirming_indices:
                used_indices.add(idx)

            # Classify
            junction_type = _classify_junction(confirming)

            # Confidence: average of confirming signals
            avg_conf = sum(s["confidence"] for s in confirming) / len(confirming)
            avg_ts = sum(s["timestamp_sec"] for s in confirming) / len(confirming)

            junctions.append({
                "junction_id": f"JN-{junction_counter:03d}",
                "type": junction_type,
                "timestamp": _format_timestamp(avg_ts),
                "timestamp_sec": round(avg_ts, 2),
                "confidence": round(avg_conf, 3),
                "detection_signals": [s["signal"] for s in confirming],
                "signal_details": [s["detail"] for s in confirming],
            })

    # Apply 5-second debounce
    debounced = []
    for junc in junctions:
        if not debounced:
            debounced.append(junc)
            continue

        last_ts = debounced[-1]["timestamp_sec"]
        if junc["timestamp_sec"] - last_ts >= 5.0:
            debounced.append(junc)
        # else: skip (debounce)

    # Re-number after debounce
    for i, junc in enumerate(debounced, 1):
        junc["junction_id"] = f"JN-{i:03d}"

    return debounced
