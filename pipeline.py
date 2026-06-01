"""
CrashFree India — Pipeline Entry Point
=======================================
Single-command dashcam analysis: detection, tracking, violations,
junctions, vehicle counting, JRS computation, and dashboard generation.

Usage:
    python pipeline.py --video dashcam.mp4
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import psutil

import cv2
import numpy as np
from ultralytics import YOLO

from vehicle_classifier import classify_vehicles
from violation_rules import (
    detect_triple_riding,
    detect_helmet_violation,
    detect_phone_use,
    detect_wrong_side,
    detect_signal_jumping,
)
from junction_heuristics import detect_junctions
from risk_score import compute_jrs, compute_jrs_windows
from dashboard import generate_dashboard


# ---------------------------------------------------------------------------
# Frame data extraction
# ---------------------------------------------------------------------------

def extract_frame_data(result, frame_number, video_fps):
    """Convert a single Ultralytics result into a structured dict."""
    timestamp_sec = frame_number / video_fps
    minutes = int(timestamp_sec // 60)
    seconds = int(timestamp_sec % 60)
    timestamp_str = f"{minutes:02d}:{seconds:02d}"

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            bbox = boxes.xyxy[i].cpu().numpy().tolist()
            bbox = [round(b, 1) for b in bbox]

            # Track ID: -1 if tracking not assigned
            track_id = -1
            if boxes.id is not None:
                track_id = int(boxes.id[i].item())

            cls_name = result.names.get(cls_id, f"class_{cls_id}")

            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 4),
                "bbox": bbox,  # [x1, y1, x2, y2]
                "track_id": track_id,
            })

    return {
        "frame_number": frame_number,
        "timestamp_sec": round(timestamp_sec, 3),
        "timestamp_str": timestamp_str,
        "detections": detections,
    }


# ---------------------------------------------------------------------------
# Top-3 frame annotation and extraction
# ---------------------------------------------------------------------------

def annotate_and_save_top3(violations, video_path, video_fps, output_dir):
    """Extract top-3 confidence frames per violation type, annotate, save as PNG."""
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("[WARN] Cannot reopen video for frame annotation.")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for violation in violations:
        vtype = violation["type"]
        instances = violation.get("instances", [])

        # Find top-3 by confidence
        top3 = sorted(instances, key=lambda x: x.get("confidence", 0), reverse=True)[:3]

        for rank, inst in enumerate(top3, 1):
            frame_num = inst.get("frame_number", 0)
            bbox = inst.get("bbox", [])
            conf = inst.get("confidence", 0)

            if frame_num >= total_frames or frame_num < 0:
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if not ret:
                continue

            # Draw bounding box
            if len(bbox) == 4:
                x1, y1, x2, y2 = [int(b) for b in bbox]
                # Color based on violation type
                colors = {
                    "triple_riding": (0, 0, 255),
                    "helmet_less": (0, 165, 255),
                    "phone_use": (255, 0, 255),
                    "wrong_side": (0, 255, 255),
                    "signal_jumping": (0, 0, 200),
                }
                color = colors.get(vtype, (0, 255, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                # Label
                label = f"{vtype} | conf: {conf:.2f}"
                font_scale = 0.6
                thickness = 2
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

            filename = f"{vtype}_top{rank}_frame{frame_num}.png"
            filepath = os.path.join(frames_dir, filename)
            cv2.imwrite(filepath, frame)

    cap.release()


# ---------------------------------------------------------------------------
# Mark top-3 flags on violation instances
# ---------------------------------------------------------------------------

def mark_top3_flags(violations):
    """Set top3_flag=True on the top 3 confidence instances per violation type."""
    for violation in violations:
        instances = violation.get("instances", [])
        sorted_insts = sorted(instances, key=lambda x: x.get("confidence", 0), reverse=True)
        top3_ids = set()
        for inst in sorted_insts[:3]:
            top3_ids.add(id(inst))

        for inst in instances:
            inst["top3_flag"] = id(inst) in top3_ids


# ---------------------------------------------------------------------------
# Build results JSON
# ---------------------------------------------------------------------------

def build_results_json(video_meta, violations, junctions, vehicles, jrs_result, jrs_windows):
    """Assemble the complete results.json structure per PRD §2.7."""
    total_violations = sum(v["count"] for v in violations)
    total_junctions = len(junctions)

    results = {
        "video_meta": video_meta,
        "summary": {
            "total_violations": total_violations,
            "total_junctions": total_junctions,
            "total_unique_vehicles": vehicles["unique_count"],
            "journey_risk_score": jrs_result["journey_risk_score"],
            "jrs_rating": jrs_result["jrs_rating"],
        },
        "violations": violations,
        "junctions": junctions,
        "vehicles": vehicles,
        "jrs_windows": jrs_windows,
        "jrs_components": jrs_result.get("jrs_components", {}),
    }
    return results


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    print("\n=== DIAGNOSTIC ===")
    print(f"CUDA available:   {torch.cuda.is_available()}")
    print(f"CUDA device:      {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
    print(f"RAM total:        {psutil.virtual_memory().total / 1e9:.1f} GB")
    print(f"RAM available:    {psutil.virtual_memory().available / 1e9:.1f} GB")
    print(f"Swap used:        {psutil.swap_memory().used / 1e9:.2f} GB")
    print(f"PyTorch version:  {torch.__version__}")
    print("==================\n")

    parser = argparse.ArgumentParser(description="CrashFree India — Dashcam Analysis Pipeline")
    parser.add_argument("--video", required=True, help="Path to dashcam MP4 file")
    parser.add_argument("--output", default="output", help="Output directory (default: output)")
    args = parser.parse_args()

    video_path = args.video
    output_dir = args.output

    if not os.path.isfile(video_path):
        print(f"[ERROR] Video file not found: {video_path}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "frames"), exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 1: Video metadata via OpenCV
    # -----------------------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_seconds = total_frame_count / video_fps if video_fps > 0 else 0
    cap.release()

    effective_fps = round(video_fps / 3, 1)  # vid_stride=3

    video_meta = {
        "filename": os.path.basename(video_path),
        "duration_seconds": round(duration_seconds, 1),
        "total_frames": total_frame_count,
        "original_fps": round(video_fps, 1),
        "processed_fps": effective_fps,
        "resolution": f"{frame_width}x{frame_height}",
        "model": "yolov8s-v1",
        "tracker": "bytetrack",
        "vid_stride": 3,
    }

    print("=" * 60)
    print("CrashFree India — Road Intelligence Pipeline")
    print("=" * 60)
    print(f"Video:      {video_meta['filename']}")
    print(f"Duration:   {duration_seconds:.1f}s ({duration_seconds/60:.1f} min)")
    print(f"Resolution: {frame_width}x{frame_height} @ {video_fps:.1f} fps")
    print(f"Effective:  ~{effective_fps} fps (vid_stride=3)")
    print("-" * 60)

    # -----------------------------------------------------------------------
    # Step 2: YOLOv8s + ByteTrack inference
    # -----------------------------------------------------------------------
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[1/7] Loading YOLOv8s model on {device}...")
    model = YOLO("yolov8s.pt")
    model.to(device)

    print("[2/7] Running inference with ByteTrack tracking...")
    start_time = time.time()

    frames_data = []
    frame_counter = 0

    results_stream = model.track(
        source=video_path,
        tracker="bytetrack.yaml",
        conf=0.25,
        iou=0.5,
        vid_stride=3,
        imgsz=640,
        stream=True,
        verbose=False,
        device=device,
        half=(device == "cuda:0"),
    )

    for result in results_stream:
        # Compute actual frame number (vid_stride=3 means frames 0, 3, 6, ...)
        actual_frame_number = frame_counter * 3
        frame_data = extract_frame_data(result, actual_frame_number, video_fps)
        frame_data["frame_width"] = frame_width
        frame_data["frame_height"] = frame_height
        frames_data.append(frame_data)
        frame_counter += 1

        if frame_counter == 50:
            elapsed = time.time() - start_time
            print(f"  [Diagnostic] 50 frames in {elapsed:.1f}s = {50/elapsed:.1f} fps")
            print(f"  [Diagnostic] vid_stride working: expected ~{total_frame_count//3} total frames.")

        if frame_counter % 100 == 0:
            elapsed = time.time() - start_time
            fps_actual = frame_counter / elapsed if elapsed > 0 else 0
            mem_gb = psutil.virtual_memory().used / 1e9
            print(f"  Processed {frame_counter} frames ({fps_actual:.1f} fps) | RAM: {mem_gb:.1f} GB...")

    inference_time = time.time() - start_time
    print(f"  Inference complete: {frame_counter} frames in {inference_time:.1f}s "
          f"({frame_counter/inference_time:.1f} fps)")

    # -----------------------------------------------------------------------
    # Step 3: Vehicle classification + density
    # -----------------------------------------------------------------------
    print("[3/7] Classifying vehicles + computing density...")
    vehicles = classify_vehicles(frames_data, video_fps)
    print(f"  Unique vehicles: {vehicles['unique_count']} | "
          f"2W={vehicles['categories']['2W']['count']}, "
          f"LMV={vehicles['categories']['LMV']['count']}, "
          f"HMV={vehicles['categories']['HMV']['count']}, "
          f"Others={vehicles['categories']['Others']['count']}")

    # -----------------------------------------------------------------------
    # Step 4: Violation detection
    # -----------------------------------------------------------------------
    print("[4/7] Running violation detection rules...")
    v_triple = detect_triple_riding(frames_data)
    print(f"  Triple riding: {v_triple['count']} events")

    v_helmet = detect_helmet_violation(frames_data)
    print(f"  Helmet-less:   {v_helmet['count']} events")

    v_phone = detect_phone_use(frames_data)
    print(f"  Phone use:     {v_phone['count']} events")

    v_wrong = detect_wrong_side(frames_data, junctions_events=[])
    print(f"  Wrong-side:    {v_wrong['count']} events")

    v_signal = detect_signal_jumping(frames_data, video_fps)
    print(f"  Signal jump:   {v_signal['count']} events")

    violations = [v_triple, v_helmet, v_phone, v_wrong, v_signal]

    # -----------------------------------------------------------------------
    # Step 5: Junction detection
    # -----------------------------------------------------------------------
    print("[5/7] Detecting junctions...")
    junctions = detect_junctions(frames_data, video_fps, frame_width, frame_height)
    print(f"  Junctions detected: {len(junctions)}")

    # Re-run wrong-side with junction proximity data
    if junctions:
        v_wrong = detect_wrong_side(frames_data, junctions_events=junctions)
        violations[3] = v_wrong

    # -----------------------------------------------------------------------
    # Step 6: Mark top-3 + JRS computation
    # -----------------------------------------------------------------------
    print("[6/7] Computing Journey Risk Score + marking top-3...")
    mark_top3_flags(violations)

    duration_min = duration_seconds / 60.0

    # Build partial results for JRS
    partial_results = {
        "summary": {
            "total_violations": sum(v["count"] for v in violations),
            "total_junctions": len(junctions),
        },
        "vehicles": vehicles,
    }

    jrs_result = compute_jrs(partial_results, duration_min)
    jrs_windows = compute_jrs_windows(
        violations, junctions, vehicles, duration_seconds, window_size=30
    )

    print(f"  JRS: {jrs_result['journey_risk_score']} ({jrs_result['jrs_rating'].upper()})")

    # -----------------------------------------------------------------------
    # Step 7: Write outputs
    # -----------------------------------------------------------------------
    print("[7/7] Writing outputs...")

    # Build final JSON
    results = build_results_json(video_meta, violations, junctions, vehicles, jrs_result, jrs_windows)

    # Write results.json
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  JSON:      {json_path}")

    # Annotate and save top-3 frames
    annotate_and_save_top3(violations, video_path, video_fps, output_dir)
    frames_dir = os.path.join(output_dir, "frames")
    frame_files = [f for f in os.listdir(frames_dir) if f.endswith(".png")]
    print(f"  Frames:    {len(frame_files)} annotated PNGs in {frames_dir}")

    # Generate dashboard
    dashboard_path = os.path.join(output_dir, "dashboard.html")
    generate_dashboard(results, dashboard_path)
    print(f"  Dashboard: {dashboard_path}")

    print("=" * 60)
    print("Pipeline complete!")
    print(f"  Open {dashboard_path} in your browser to view results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
