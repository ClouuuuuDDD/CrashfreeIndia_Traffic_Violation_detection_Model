"""
CrashFree India — Vehicle Classifier
=====================================
COCO class → Indian vehicle category mapping with ByteTrack de-duplication.
Implements PRD §2.5: category mapping, unique counting, density time series.
"""


# ---------------------------------------------------------------------------
# COCO → Indian category mapping (PRD §2.5)
# ---------------------------------------------------------------------------

# COCO class IDs for vehicle types
COCO_VEHICLE_CLASSES = {
    0: "person",       # Not a vehicle, but needed for reference
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Mapping table: COCO class name → Indian category
COCO_TO_INDIAN = {
    "motorcycle": "2W",
    "bicycle": "Others",
    "car": "LMV",
    "bus": "HMV",
    "truck": "HMV",
}

# COCO class IDs that are vehicles
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}

# Additional COCO IDs that might appear
EXTENDED_VEHICLE_IDS = {
    1: "Others",   # bicycle
    2: "LMV",     # car
    3: "2W",      # motorcycle
    5: "HMV",     # bus
    6: "LMV",     # train → map as LMV (rare edge case)
    7: "HMV",     # truck
}


def _map_to_indian_category(class_name, class_id, bbox, frame_width=640):
    """
    Map a COCO detection to an Indian vehicle category.
    
    Includes the auto-rickshaw aspect ratio rule from PRD §2.5:
    aspect_ratio 1.0–1.5 + height 70–130px → LMV (auto-rickshaw proxy)
    
    Returns: (category, classification_note)
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    aspect_ratio = height / max(width, 1)

    # Direct mapping for known classes
    if class_name in COCO_TO_INDIAN:
        category = COCO_TO_INDIAN[class_name]

        # Motorcycle width check: > 40px at 640px frame = motorised 2W
        if class_name == "motorcycle":
            if width < 40 and frame_width >= 600:
                return "Others", "small_motorcycle_or_moped"
            return "2W", None

        # Auto-rickshaw rule: car-like detection with specific aspect ratio
        if class_name == "car":
            if 1.0 <= aspect_ratio <= 1.5 and 70 <= height <= 130:
                return "LMV", "aspect_ratio_rule"

        return category, None

    # Fall back to class_id mapping
    if class_id in EXTENDED_VEHICLE_IDS:
        return EXTENDED_VEHICLE_IDS[class_id], None

    return "Others", "uncertain"


def _is_vehicle_class(class_name, class_id):
    """Check if a detection is a vehicle."""
    return (class_name in COCO_TO_INDIAN or class_id in VEHICLE_CLASS_IDS)


# ---------------------------------------------------------------------------
# Main classification function
# ---------------------------------------------------------------------------

def classify_vehicles(frames_data, video_fps):
    """
    Classify all detected vehicles, de-duplicate via track_id,
    and compute density time series at 1-second resolution.
    
    Args:
        frames_data: list of frame dicts from pipeline inference
        video_fps: original video FPS
        
    Returns:
        dict with unique_count, dedup_note, categories, density_over_time
    """
    unique_vehicles = {}
    per_second_active = {}  # second → set of active track_ids

    for frame in frames_data:
        timestamp_sec = frame["timestamp_sec"]
        second_bucket = int(timestamp_sec)
        frame_width = frame.get("frame_width", 640)

        active_in_frame = set()

        for det in frame["detections"]:
            class_name = det["class_name"]
            class_id = det["class_id"]
            track_id = det["track_id"]
            bbox = det["bbox"]

            if not _is_vehicle_class(class_name, class_id):
                continue

            if track_id < 0:
                continue  # No valid track assigned

            category, note = _map_to_indian_category(
                class_name, class_id, bbox, frame_width
            )

            if track_id not in unique_vehicles:
                unique_vehicles[track_id] = {
                    "first_seen": timestamp_sec,
                    "last_seen": timestamp_sec,
                    "class_name": class_name,
                    "category": category,
                    "classification_note": note,
                    "lifetime_frames": 0,
                }

            unique_vehicles[track_id]["lifetime_frames"] += 1
            unique_vehicles[track_id]["last_seen"] = timestamp_sec
            active_in_frame.add(track_id)

        # Record active vehicles per second
        if second_bucket not in per_second_active:
            per_second_active[second_bucket] = set()
        per_second_active[second_bucket].update(active_in_frame)

    # -----------------------------------------------------------------------
    # De-duplication: lifetime >= 8 frames (PRD §2.5)
    # -----------------------------------------------------------------------
    valid_vehicles = {
        k: v for k, v in unique_vehicles.items()
        if v["lifetime_frames"] >= 8
    }

    # -----------------------------------------------------------------------
    # Category counts
    # -----------------------------------------------------------------------
    category_counts = {"2W": 0, "LMV": 0, "HMV": 0, "Others": 0}
    for v in valid_vehicles.values():
        cat = v["category"]
        if cat in category_counts:
            category_counts[cat] += 1
        else:
            category_counts["Others"] += 1

    total = sum(category_counts.values())
    categories = {}
    for cat, count in category_counts.items():
        pct = round((count / max(total, 1)) * 100, 1)
        categories[cat] = {"count": count, "pct": pct}

    # -----------------------------------------------------------------------
    # Density time series at 1-second resolution (PRD §2.5)
    # -----------------------------------------------------------------------
    if frames_data:
        max_second = int(max(f["timestamp_sec"] for f in frames_data))
    else:
        max_second = 0

    density_over_time = []
    for sec in range(max_second + 1):
        active_count = len(per_second_active.get(sec, set()))
        minutes = sec // 60
        secs = sec % 60
        density_over_time.append({
            "timestamp": f"{minutes:02d}:{secs:02d}",
            "second": sec,
            "active_vehicles": active_count,
        })

    return {
        "unique_count": len(valid_vehicles),
        "dedup_note": "ByteTrack re-entry may cause ≤10% over-count. "
                      "track_id lifetime ≥ 8 frames required for counting.",
        "categories": categories,
        "density_over_time": density_over_time,
    }
