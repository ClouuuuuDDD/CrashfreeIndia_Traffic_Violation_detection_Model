"""
CrashFree India — Journey Risk Score (JRS)
===========================================
Pure Python arithmetic on final analysis results.
Implements PRD §2.6 exactly: weighted formula, normalization, 30s windows.

JRS Formula:
    vpm = violations / max(duration_min, 0.1)
    v_score = min(10.0, vpm * 2.0)
    j_score = min(10.0, junctions * 0.8)
    t_score = min(10.0, avg_vehicles * 0.5)
    jrs = v_score * 0.50 + j_score * 0.30 + t_score * 0.20

Rating:
    green  if jrs < 4
    amber  if jrs < 7
    red    if jrs >= 7
"""


def compute_jrs(results, duration_min, route_km=None):
    """
    Compute the Journey Risk Score from analysis results.
    
    Args:
        results: dict with summary.total_violations, summary.total_junctions,
                 vehicles.density_over_time
        duration_min: video duration in minutes
        route_km: optional route distance in km (not available from dashcam alone)
        
    Returns:
        dict with journey_risk_score, jrs_rating, jrs_components
    """
    violations = results["summary"]["total_violations"]
    junctions = results["summary"]["total_junctions"]
    density_ts = results["vehicles"]["density_over_time"]

    # Violation rate score (weight: 0.50)
    vpm = violations / max(duration_min, 0.1)
    v_score = min(10.0, vpm * 2.0)

    # Junction density score (weight: 0.30)
    if route_km:
        j_score = min(10.0, (junctions / route_km) * 2.0)
    else:
        j_score = min(10.0, junctions * 0.8)

    # Traffic density score (weight: 0.20)
    if density_ts:
        avg_vehicles = sum(
            d["active_vehicles"] for d in density_ts
        ) / len(density_ts)
    else:
        avg_vehicles = 0.0
    t_score = min(10.0, avg_vehicles * 0.5)

    # Weighted composite
    jrs = round(v_score * 0.50 + j_score * 0.30 + t_score * 0.20, 2)

    # Rating thresholds
    if jrs < 4:
        rating = "green"
    elif jrs < 7:
        rating = "amber"
    else:
        rating = "red"

    return {
        "journey_risk_score": jrs,
        "jrs_rating": rating,
        "jrs_components": {
            "violation_score": round(v_score, 2),
            "violation_weight": 0.50,
            "violations_per_min": round(vpm, 2),
            "junction_score": round(j_score, 2),
            "junction_weight": 0.30,
            "junction_count": junctions,
            "traffic_density_score": round(t_score, 2),
            "traffic_density_weight": 0.20,
            "avg_active_vehicles": round(avg_vehicles, 2),
            "route_km": route_km,
            "duration_min": round(duration_min, 2),
        },
    }


def compute_jrs_windows(violations, junctions, vehicles, duration_seconds, window_size=30):
    """
    Compute per-window JRS values for the dashboard heat-band.
    
    Each 30-second window gets its own JRS based on violations, junctions,
    and traffic density within that window.
    
    Args:
        violations: list of violation dicts (each with instances[].timestamp_sec)
        junctions: list of junction event dicts
        vehicles: vehicles dict with density_over_time
        duration_seconds: total video duration in seconds
        window_size: window size in seconds (default 30)
        
    Returns:
        list of window dicts with start, end, jrs, rating
    """
    if duration_seconds <= 0:
        return []

    density_ts = vehicles.get("density_over_time", [])
    density_by_sec = {d["second"]: d["active_vehicles"] for d in density_ts if "second" in d}

    windows = []
    window_start = 0

    while window_start < duration_seconds:
        window_end = min(window_start + window_size, duration_seconds)
        window_duration_min = (window_end - window_start) / 60.0

        # Count violations in this window
        window_violations = 0
        for v in violations:
            for inst in v.get("instances", []):
                ts = inst.get("timestamp_sec", 0)
                if window_start <= ts < window_end:
                    window_violations += 1

        # Count junctions in this window
        window_junctions = 0
        for j in junctions:
            ts = j.get("timestamp_sec", 0)
            if window_start <= ts < window_end:
                window_junctions += 1

        # Average density in this window
        density_values = []
        for sec in range(int(window_start), int(window_end)):
            density_values.append(density_by_sec.get(sec, 0))

        avg_density = sum(density_values) / max(len(density_values), 1)

        # Compute window JRS using same formula
        vpm = window_violations / max(window_duration_min, 0.1)
        v_score = min(10.0, vpm * 2.0)
        j_score = min(10.0, window_junctions * 0.8)
        t_score = min(10.0, avg_density * 0.5)
        jrs = round(v_score * 0.50 + j_score * 0.30 + t_score * 0.20, 2)

        if jrs < 4:
            rating = "green"
        elif jrs < 7:
            rating = "amber"
        else:
            rating = "red"

        m_start = int(window_start // 60)
        s_start = int(window_start % 60)
        m_end = int(window_end // 60)
        s_end = int(window_end % 60)

        windows.append({
            "window_start": f"{m_start:02d}:{s_start:02d}",
            "window_end": f"{m_end:02d}:{s_end:02d}",
            "window_start_sec": window_start,
            "window_end_sec": window_end,
            "jrs": jrs,
            "rating": rating,
            "violations_in_window": window_violations,
            "junctions_in_window": window_junctions,
            "avg_density": round(avg_density, 1),
        })

        window_start += window_size

    return windows
