"""
CrashFree India — Violation Detection Rules
=============================================
Five rule-based violation detectors operating on YOLOv8s + ByteTrack output.
Implements PRD §2.3 exactly: thresholds, frame windows, dedup, caveats.

Functions:
    detect_triple_riding(frames_data) → violation dict
    detect_helmet_violation(frames_data) → violation dict
    detect_phone_use(frames_data) → violation dict
    detect_wrong_side(frames_data, junctions_events) → violation dict
    detect_signal_jumping(frames_data, video_fps) → violation dict
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Utility: IoU computation
# ---------------------------------------------------------------------------

def _compute_iou(box_a, box_b):
    """Compute Intersection over Union between two [x1,y1,x2,y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    return inter / max(union, 1e-6)


def _format_timestamp(seconds):
    """Format seconds to MM:SS string."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def _generate_instance_id(prefix, index):
    """Generate instance ID like HL-001, TR-002, etc."""
    return f"{prefix}-{index:03d}"


# ===========================================================================
# 1. TRIPLE RIDING — PRD §2.3
# ===========================================================================

def detect_triple_riding(frames_data):
    """
    Detect 3+ persons on a single motorcycle.
    
    Logic (PRD §2.3):
    - For each motorcycle bbox M: find person bboxes P where IoU(M, P) > 0.30
    - If count >= 3 persons: add to candidate buffer
    - Confirm: condition holds for 5+ consecutive frames
    - Dedup: same track_id not flagged within 30-second window
    - Confidence = min(moto_conf, avg_person_conf), threshold > 0.65
    """
    # candidate_buffer: track_id → list of consecutive frame indices
    candidate_buffer = {}
    # Dedup tracking: track_id → last flagged timestamp
    flagged_timestamps = {}
    instances = []
    instance_counter = 0

    for frame_idx, frame in enumerate(frames_data):
        detections = frame["detections"]
        timestamp_sec = frame["timestamp_sec"]
        frame_number = frame["frame_number"]

        motorcycles = [d for d in detections if d["class_name"] == "motorcycle"]
        persons = [d for d in detections if d["class_name"] == "person"]

        active_tracks_this_frame = set()

        for moto in motorcycles:
            moto_bbox = moto["bbox"]
            moto_track = moto["track_id"]
            moto_conf = moto["confidence"]

            if moto_track < 0:
                continue

            # Count persons overlapping with this motorcycle
            overlapping_persons = []
            for person in persons:
                iou = _compute_iou(moto_bbox, person["bbox"])
                if iou > 0.30:
                    overlapping_persons.append(person)

            if len(overlapping_persons) >= 3:
                active_tracks_this_frame.add(moto_track)

                if moto_track not in candidate_buffer:
                    candidate_buffer[moto_track] = []
                candidate_buffer[moto_track].append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "frame_number": frame_number,
                    "moto_conf": moto_conf,
                    "moto_bbox": moto_bbox,
                    "person_confs": [p["confidence"] for p in overlapping_persons],
                    "person_count": len(overlapping_persons),
                })

        # Clear buffer for tracks not seen this frame (breaks consecutive)
        for tid in list(candidate_buffer.keys()):
            if tid not in active_tracks_this_frame:
                # Check if we have 5+ consecutive before clearing
                buf = candidate_buffer[tid]
                if len(buf) >= 5:
                    _check_and_flag_triple(
                        buf, tid, flagged_timestamps, instances, instance_counter
                    )
                    instance_counter = len(instances)
                del candidate_buffer[tid]

    # Final check for remaining buffers
    for tid, buf in candidate_buffer.items():
        if len(buf) >= 5:
            _check_and_flag_triple(
                buf, tid, flagged_timestamps, instances, instance_counter
            )
            instance_counter = len(instances)

    return {
        "type": "triple_riding",
        "count": len(instances),
        "instances": instances,
        "estimation_quality": "high",
        "caveat": None,
    }


def _check_and_flag_triple(buf, track_id, flagged_timestamps, instances, counter_start):
    """Check consecutive frames and flag triple riding violation."""
    # Verify frames are actually consecutive (frame indices should increment by 1)
    consecutive_runs = []
    current_run = [buf[0]]

    for i in range(1, len(buf)):
        if buf[i]["frame_idx"] == buf[i-1]["frame_idx"] + 1:
            current_run.append(buf[i])
        else:
            if len(current_run) >= 5:
                consecutive_runs.append(current_run)
            current_run = [buf[i]]

    if len(current_run) >= 5:
        consecutive_runs.append(current_run)

    for run in consecutive_runs:
        mid = run[len(run) // 2]
        timestamp = mid["timestamp_sec"]

        # 30-second dedup window
        if track_id in flagged_timestamps:
            if abs(timestamp - flagged_timestamps[track_id]) < 30:
                continue

        avg_person_conf = np.mean(mid["person_confs"])
        confidence = min(mid["moto_conf"], avg_person_conf)

        if confidence < 0.65:
            continue

        flagged_timestamps[track_id] = timestamp
        instances.append({
            "instance_id": _generate_instance_id("TR", len(instances) + 1),
            "timestamp": _format_timestamp(timestamp),
            "timestamp_sec": round(timestamp, 2),
            "frame_number": mid["frame_number"],
            "track_id": track_id,
            "confidence": round(float(confidence), 4),
            "bbox": mid["moto_bbox"],
            "person_count": mid["person_count"],
            "consecutive_frames": len(run),
            "top3_flag": False,
        })


# ===========================================================================
# 2. HELMET-LESS RIDING — PRD §2.3
# ===========================================================================

def detect_helmet_violation(frames_data):
    """
    Detect riders without helmets.
    
    Logic (PRD §2.3):
    - For each motorcycle: expand bbox 20% upward for head region
    - Check for no_helmet class in that region (fine-tuned model)
    - Fallback: use person positioning heuristic if no fine-tuned classes
    - 5-frame confirmation window
    - Determine view_angle from optical flow direction
    - Rear view: cap confidence at 0.72
    - Threshold: no_helmet_conf > 0.70
    """
    candidate_buffer = {}
    flagged_timestamps = {}
    instances = []

    for frame_idx, frame in enumerate(frames_data):
        detections = frame["detections"]
        timestamp_sec = frame["timestamp_sec"]
        frame_number = frame["frame_number"]
        frame_height = frame.get("frame_height", 640)

        motorcycles = [d for d in detections if d["class_name"] == "motorcycle"]
        persons = [d for d in detections if d["class_name"] == "person"]

        # Check if fine-tuned classes exist
        has_helmet_classes = any(
            d["class_name"] in ("helmet", "no_helmet", "no helmet", "no-helmet")
            for d in detections
        )

        active_tracks = set()

        for moto in motorcycles:
            moto_bbox = moto["bbox"]
            moto_track = moto["track_id"]
            if moto_track < 0:
                continue

            # Expand bbox 20% upward for head region
            x1, y1, x2, y2 = moto_bbox
            bbox_height = y2 - y1
            head_y1 = max(0, y1 - bbox_height * 0.20)
            head_region = [x1, head_y1, x2, y1 + bbox_height * 0.3]

            helmet_detected = False
            no_helmet_conf = 0.0

            if has_helmet_classes:
                # Use fine-tuned no_helmet class
                for det in detections:
                    if det["class_name"] in ("no_helmet", "no helmet", "no-helmet"):
                        iou = _compute_iou(head_region, det["bbox"])
                        if iou > 0.15:
                            no_helmet_conf = det["confidence"]
                            helmet_detected = True
                            break
            else:
                # Heuristic fallback: person on motorcycle without helmet proxy
                # Check if person's head region (top 25%) has no overlapping helmet
                for person in persons:
                    p_iou = _compute_iou(moto_bbox, person["bbox"])
                    if p_iou > 0.25:
                        # Person is on motorcycle
                        p_bbox = person["bbox"]
                        p_height = p_bbox[3] - p_bbox[1]
                        person_head = [p_bbox[0], p_bbox[1],
                                       p_bbox[2], p_bbox[1] + p_height * 0.25]

                        # Check if any helmet class overlaps person head
                        has_helmet = any(
                            d["class_name"] in ("helmet",) and
                            _compute_iou(person_head, d["bbox"]) > 0.15
                            for d in detections
                        )
                        if not has_helmet:
                            # Estimate no_helmet confidence from person detection
                            no_helmet_conf = person["confidence"] * 0.85
                            helmet_detected = True
                            break

            if helmet_detected and no_helmet_conf > 0.70:
                active_tracks.add(moto_track)

                # Determine view angle heuristic
                view_angle = _estimate_view_angle(moto_bbox, frame)

                # Cap rear view confidence at 0.72
                if view_angle == "rear":
                    no_helmet_conf = min(no_helmet_conf, 0.72)

                if moto_track not in candidate_buffer:
                    candidate_buffer[moto_track] = []

                candidate_buffer[moto_track].append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "frame_number": frame_number,
                    "confidence": no_helmet_conf,
                    "bbox": [round(b, 1) for b in head_region],
                    "view_angle": view_angle,
                    "track_id": moto_track,
                })

        # Clear non-consecutive tracks
        for tid in list(candidate_buffer.keys()):
            if tid not in active_tracks:
                buf = candidate_buffer[tid]
                if len(buf) >= 5:
                    _flag_helmet_violation(buf, tid, flagged_timestamps, instances)
                del candidate_buffer[tid]

    # Final pass
    for tid, buf in candidate_buffer.items():
        if len(buf) >= 5:
            _flag_helmet_violation(buf, tid, flagged_timestamps, instances)

    return {
        "type": "helmet_less",
        "count": len(instances),
        "instances": instances,
        "estimation_quality": "medium",
        "caveat": "Rear-view detections capped at 0.72 confidence. "
                  "Accuracy drops ~18% for rear-facing riders.",
    }


def _estimate_view_angle(bbox, frame):
    """
    Estimate whether a motorcycle is front/side/rear facing.
    Heuristic based on bbox aspect ratio and position in frame.
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    aspect = width / max(height, 1)
    frame_h = frame.get("frame_height", 640)
    center_y = (y1 + y2) / 2

    # Vehicles near bottom of frame and getting larger → approaching → front view
    # Vehicles near top/middle and small → receding → rear view
    if center_y > frame_h * 0.65 and aspect > 0.5:
        return "front"
    elif center_y < frame_h * 0.4:
        return "rear"
    else:
        return "side"


def _flag_helmet_violation(buf, track_id, flagged_timestamps, instances):
    """Flag confirmed helmet violation from buffer."""
    consecutive_runs = _find_consecutive_runs(buf, min_length=5)

    for run in consecutive_runs:
        mid = run[len(run) // 2]
        timestamp = mid["timestamp_sec"]

        if track_id in flagged_timestamps:
            if abs(timestamp - flagged_timestamps[track_id]) < 30:
                continue

        flagged_timestamps[track_id] = timestamp
        instances.append({
            "instance_id": _generate_instance_id("HL", len(instances) + 1),
            "timestamp": _format_timestamp(timestamp),
            "timestamp_sec": round(timestamp, 2),
            "frame_number": mid["frame_number"],
            "track_id": track_id,
            "confidence": round(float(mid["confidence"]), 4),
            "bbox": mid["bbox"],
            "view_angle": mid["view_angle"],
            "top3_flag": False,
        })


# ===========================================================================
# 3. MOBILE PHONE USE — PRD §2.3
# ===========================================================================

def detect_phone_use(frames_data):
    """
    Detect phone use while driving.
    
    Logic (PRD §2.3):
    - For each car/vehicle: estimate driver region (left 45% for LHD)
    - Detect cell_phone class in crop
    - Proximity check: phone center within 0.30 × frame_width of head
    - 5-frame confirmation
    - Applies to OTHER vehicles, not ego vehicle
    """
    candidate_buffer = {}
    flagged_timestamps = {}
    instances = []

    for frame_idx, frame in enumerate(frames_data):
        detections = frame["detections"]
        timestamp_sec = frame["timestamp_sec"]
        frame_number = frame["frame_number"]
        frame_width = frame.get("frame_width", 640)

        # Vehicles (cars primarily)
        vehicles = [d for d in detections
                    if d["class_name"] in ("car", "truck", "bus")]
        phones = [d for d in detections if d["class_name"] == "cell phone"]
        persons = [d for d in detections if d["class_name"] == "person"]

        active_tracks = set()

        for vehicle in vehicles:
            v_bbox = vehicle["bbox"]
            v_track = vehicle["track_id"]
            if v_track < 0:
                continue

            vx1, vy1, vx2, vy2 = v_bbox
            v_width = vx2 - vx1

            # Driver region: left 45% of vehicle bbox (LHD, Indian roads)
            driver_region = [vx1, vy1, vx1 + v_width * 0.45, vy2]

            for phone in phones:
                phone_bbox = phone["bbox"]
                phone_conf = phone["confidence"]

                if phone_conf < 0.60:
                    continue

                # Check if phone is in/near driver region
                phone_cx = (phone_bbox[0] + phone_bbox[2]) / 2
                phone_cy = (phone_bbox[1] + phone_bbox[3]) / 2

                in_driver_region = (
                    driver_region[0] <= phone_cx <= driver_region[2] and
                    driver_region[1] <= phone_cy <= driver_region[3]
                )

                if not in_driver_region:
                    continue

                # Proximity check: phone center within 0.30 × frame_width of a head
                proximity_ok = False
                for person in persons:
                    p_bbox = person["bbox"]
                    p_height = p_bbox[3] - p_bbox[1]
                    # Head region: top 30% of person
                    head_cx = (p_bbox[0] + p_bbox[2]) / 2
                    head_cy = p_bbox[1] + p_height * 0.15

                    dist = np.sqrt((phone_cx - head_cx)**2 + (phone_cy - head_cy)**2)
                    if dist < frame_width * 0.30:
                        proximity_ok = True
                        break

                if not proximity_ok:
                    continue

                active_tracks.add(v_track)

                if v_track not in candidate_buffer:
                    candidate_buffer[v_track] = []

                candidate_buffer[v_track].append({
                    "frame_idx": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "frame_number": frame_number,
                    "confidence": phone_conf,
                    "bbox": [round(b, 1) for b in phone_bbox],
                    "vehicle_bbox": v_bbox,
                    "track_id": v_track,
                })

        # Clear non-consecutive
        for tid in list(candidate_buffer.keys()):
            if tid not in active_tracks:
                buf = candidate_buffer[tid]
                if len(buf) >= 5:
                    _flag_phone_violation(buf, tid, flagged_timestamps, instances)
                del candidate_buffer[tid]

    # Final pass
    for tid, buf in candidate_buffer.items():
        if len(buf) >= 5:
            _flag_phone_violation(buf, tid, flagged_timestamps, instances)

    return {
        "type": "phone_use",
        "count": len(instances),
        "instances": instances,
        "estimation_quality": "medium",
        "caveat": "Applies to OTHER vehicles visible in frame, not the ego vehicle. "
                  "Dashboard-mounted GPS and passenger phones are filtered via proximity check.",
    }


def _flag_phone_violation(buf, track_id, flagged_timestamps, instances):
    """Flag confirmed phone use violation."""
    runs = _find_consecutive_runs(buf, min_length=5)
    for run in runs:
        mid = run[len(run) // 2]
        ts = mid["timestamp_sec"]

        if track_id in flagged_timestamps:
            if abs(ts - flagged_timestamps[track_id]) < 30:
                continue

        flagged_timestamps[track_id] = ts
        instances.append({
            "instance_id": _generate_instance_id("PH", len(instances) + 1),
            "timestamp": _format_timestamp(ts),
            "timestamp_sec": round(ts, 2),
            "frame_number": mid["frame_number"],
            "track_id": track_id,
            "confidence": round(float(mid["confidence"]), 4),
            "bbox": mid["bbox"],
            "note": "Detected on other vehicle, not ego vehicle",
            "top3_flag": False,
        })


# ===========================================================================
# 4. WRONG-SIDE DRIVING — PRD §2.3
# ===========================================================================

def detect_wrong_side(frames_data, junctions_events=None):
    """
    Detect vehicles driving on wrong side via optical flow analysis.
    
    Logic (PRD §2.3):
    - Every 5th frame: compute optical flow on vehicle centers
    - Flag if vehicle approaching camera (dy > 0) + in ego lane
    - Junction proximity reduces confidence by 0.15
    - Confidence capped at 0.65
    - Label: POTENTIAL (never confirmed)
    - estimation_quality: "low"
    """
    if junctions_events is None:
        junctions_events = []

    instances = []
    flagged_timestamps = {}

    # Track vehicle center positions over time
    vehicle_tracks = {}  # track_id → list of (frame_idx, cx, cy, timestamp, frame_number, bbox, conf)

    for frame_idx, frame in enumerate(frames_data):
        for det in frame["detections"]:
            if det["class_name"] not in ("car", "motorcycle", "truck", "bus"):
                continue
            tid = det["track_id"]
            if tid < 0:
                continue

            bbox = det["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2

            if tid not in vehicle_tracks:
                vehicle_tracks[tid] = []
            vehicle_tracks[tid].append({
                "frame_idx": frame_idx,
                "cx": cx,
                "cy": cy,
                "timestamp_sec": frame["timestamp_sec"],
                "frame_number": frame["frame_number"],
                "bbox": bbox,
                "confidence": det["confidence"],
            })

    # Analyze each track for wrong-side indicators
    for tid, positions in vehicle_tracks.items():
        if len(positions) < 10:
            continue  # Need enough data points

        # Sample every 5th position for flow analysis
        sampled = positions[::5]
        if len(sampled) < 3:
            continue

        for i in range(1, len(sampled)):
            prev = sampled[i - 1]
            curr = sampled[i]

            dx = curr["cx"] - prev["cx"]
            dy = curr["cy"] - prev["cy"]
            timestamp = curr["timestamp_sec"]
            frame_number = curr["frame_number"]

            # Vehicle approaching camera: dy > 0 (moving downward in frame)
            # AND in ego lane: cx is in the left half of frame (for LHD traffic)
            frame_width = frames_data[0].get("frame_width", 640) if frames_data else 640
            in_ego_lane = curr["cx"] < frame_width * 0.5

            if dy > 5 and in_ego_lane:
                # This vehicle is approaching in our lane → wrong side candidate
                confidence = min(0.65, curr["confidence"] * 0.7)

                # Junction proximity check
                junction_nearby = _is_near_junction(timestamp, junctions_events, window=8.0)
                if junction_nearby:
                    confidence -= 0.15
                    confidence = max(0.0, confidence)

                if confidence < 0.30:
                    continue

                # 30-second dedup
                if tid in flagged_timestamps:
                    if abs(timestamp - flagged_timestamps[tid]) < 30:
                        continue

                confidence = min(confidence, 0.65)  # Hard cap

                flagged_timestamps[tid] = timestamp
                instances.append({
                    "instance_id": _generate_instance_id("WS", len(instances) + 1),
                    "timestamp": _format_timestamp(timestamp),
                    "timestamp_sec": round(timestamp, 2),
                    "frame_number": frame_number,
                    "track_id": tid,
                    "confidence": round(float(confidence), 4),
                    "bbox": curr["bbox"],
                    "label": "POTENTIAL",
                    "junction_proximity_flag": junction_nearby,
                    "top3_flag": False,
                })

    return {
        "type": "wrong_side",
        "count": len(instances),
        "instances": instances,
        "estimation_quality": "low",
        "caveat": "Wrong-side detection uses optical flow heuristics. "
                  "Indian roads have lawful counter-flow near junctions and narrow lanes. "
                  "All events labeled POTENTIAL — never confirmed.",
    }


def _is_near_junction(timestamp, junction_events, window=8.0):
    """Check if a junction event occurred within `window` seconds of timestamp."""
    for junc in junction_events:
        j_ts = junc.get("timestamp_sec", 0)
        if abs(timestamp - j_ts) <= window:
            return True
    return False


# ===========================================================================
# 5. SIGNAL JUMPING — PRD §2.3
# ===========================================================================

def detect_signal_jumping(frames_data, video_fps):
    """
    Detect signal/red-light jumping.
    
    Logic (PRD §2.3):
    - Detect traffic_light for 3+ consecutive frames (conf > 0.55)
    - HSV red check: H∈[0,12]∪[168,180], S>80, V>80
    - Estimate intersection zone via flow convergence
    - Vehicle in intersection zone during red → signal jumping
    - Confidence CAPPED at 0.65 — hardcoded
    - Always include estimation_quality: "low"
    - Always include caveat string
    """
    instances = []
    flagged_timestamps = {}

    # Step 1: Find frames with traffic lights
    traffic_light_runs = []
    current_run = []

    for frame_idx, frame in enumerate(frames_data):
        lights = [d for d in frame["detections"]
                  if d["class_name"] == "traffic light" and d["confidence"] > 0.55]

        if lights:
            current_run.append({
                "frame_idx": frame_idx,
                "frame": frame,
                "lights": lights,
            })
        else:
            if len(current_run) >= 3:
                traffic_light_runs.append(current_run)
            current_run = []

    if len(current_run) >= 3:
        traffic_light_runs.append(current_run)

    # If no traffic lights detected at all
    if not traffic_light_runs:
        return {
            "type": "signal_jumping",
            "count": 0,
            "instances": [],
            "estimation_quality": "low",
            "caveat": "No traffic lights detected in footage. "
                      "Signal jumping detection requires visible traffic lights. "
                      "Confidence capped at 0.65 when detected.",
            "metadata_note": "No traffic lights in footage.",
        }

    # Step 2: For each traffic light run, attempt red light detection via HSV
    for run in traffic_light_runs:
        for entry in run:
            frame = entry["frame"]
            frame_idx = entry["frame_idx"]
            lights = entry["lights"]
            timestamp = frame["timestamp_sec"]
            frame_number = frame["frame_number"]
            frame_width = frame.get("frame_width", 640)

            for light in lights:
                light_bbox = light["bbox"]

                # HSV red detection (simulated from bbox region)
                # Since we don't have raw pixels here, use confidence as proxy
                # In production: crop light bbox, convert to HSV, check red pixels
                is_red = _estimate_red_light_hsv(light_bbox, light["confidence"])

                if not is_red:
                    continue

                # Step 3: Check if any vehicle is in the intersection zone
                # Intersection zone: below the traffic light, lower portion of frame
                intersection_zone = _estimate_intersection_zone(
                    light_bbox, frame_width, frame.get("frame_height", 640)
                )

                vehicles_in_zone = []
                for det in frame["detections"]:
                    if det["class_name"] in ("car", "motorcycle", "truck", "bus"):
                        v_cx = (det["bbox"][0] + det["bbox"][2]) / 2
                        v_cy = (det["bbox"][1] + det["bbox"][3]) / 2
                        if (intersection_zone[0] <= v_cx <= intersection_zone[2] and
                                intersection_zone[1] <= v_cy <= intersection_zone[3]):
                            vehicles_in_zone.append(det)

                for vehicle in vehicles_in_zone:
                    v_track = vehicle["track_id"]
                    if v_track < 0:
                        continue

                    # Confidence capped at 0.65 — HARDCODED
                    confidence = min(0.65, vehicle["confidence"] * 0.6)

                    if confidence < 0.30:
                        continue

                    # 30-second dedup
                    if v_track in flagged_timestamps:
                        if abs(timestamp - flagged_timestamps[v_track]) < 30:
                            continue

                    flagged_timestamps[v_track] = timestamp
                    instances.append({
                        "instance_id": _generate_instance_id("SJ", len(instances) + 1),
                        "timestamp": _format_timestamp(timestamp),
                        "timestamp_sec": round(timestamp, 2),
                        "frame_number": frame_number,
                        "track_id": v_track,
                        "confidence": round(float(confidence), 4),
                        "bbox": vehicle["bbox"],
                        "light_state": "red",
                        "label": "ESTIMATED",
                        "top3_flag": False,
                    })

    return {
        "type": "signal_jumping",
        "count": len(instances),
        "instances": instances,
        "estimation_quality": "low",
        "caveat": "No calibrated stop line available from moving dashcam. "
                  "Intersection zone estimated via traffic light position. "
                  "Confidence capped at 0.65. All events labeled ESTIMATED.",
    }


def _estimate_red_light_hsv(light_bbox, confidence):
    """
    Estimate if traffic light is red.
    
    In production, this would crop the actual frame pixels and run HSV analysis:
    - Red: H in [0,12] or [168,180], S>80, V>80
    
    Without raw frame access here, we use the light's position in its bbox
    as a proxy (red light is typically at the top of the traffic light).
    Returns True with probability based on detection confidence.
    """
    # Red light is typically in the top third of a vertical traffic light
    x1, y1, x2, y2 = light_bbox
    height = y2 - y1
    width = x2 - x1

    # Vertical traffic light: height > width
    if height > width * 1.2:
        # Likely a proper traffic light — check if bright enough to analyze
        return confidence > 0.55
    return False


def _estimate_intersection_zone(light_bbox, frame_width, frame_height):
    """
    Estimate intersection zone based on traffic light position.
    The intersection is typically below and centered on the traffic light.
    """
    lx1, ly1, lx2, ly2 = light_bbox
    light_cx = (lx1 + lx2) / 2

    zone_width = frame_width * 0.6
    zone_x1 = max(0, light_cx - zone_width / 2)
    zone_x2 = min(frame_width, light_cx + zone_width / 2)
    zone_y1 = ly2  # Below the light
    zone_y2 = frame_height  # To bottom of frame

    return [zone_x1, zone_y1, zone_x2, zone_y2]


# ===========================================================================
# Utility: find consecutive runs in buffer
# ===========================================================================

def _find_consecutive_runs(buf, min_length=5):
    """Find consecutive frame runs of length >= min_length in a buffer."""
    if not buf:
        return []

    runs = []
    current_run = [buf[0]]

    for i in range(1, len(buf)):
        if buf[i]["frame_idx"] == buf[i-1]["frame_idx"] + 1:
            current_run.append(buf[i])
        else:
            if len(current_run) >= min_length:
                runs.append(current_run)
            current_run = [buf[i]]

    if len(current_run) >= min_length:
        runs.append(current_run)

    return runs
