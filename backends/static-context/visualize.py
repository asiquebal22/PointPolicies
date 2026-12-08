"""Predicted 3D paths and source-clock video overlay; no retiming or filling."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from common import read_json, write_json
from context_data import load_arrays


COLORS = (
    ("Predicted object", "magenta", (255, 0, 255), (255, 255, 0)),
    ("Predicted gripper", "limegreen", (0, 255, 0), (0, 150, 255)),
    ("Fixed context object", "orange", (0, 165, 255), (255, 180, 70)),
    ("Fixed support surface", "deepskyblue", (255, 191, 0), (100, 230, 100)),
)


def plot3d(folder):
    import plotly.graph_objects as go
    folder = Path(folder)
    with np.load(folder/"prediction.npz", allow_pickle=False) as p:
        xyz, initial, times, roles = p["xyz_m"], p["initial_xyz"], p["times_s"], p["roles"]
    figure = go.Figure()
    shown_roles = [int(role) for role in np.unique(roles)]
    for role in shown_roles:
        name, color, _, _ = COLORS[role]
        ids = np.flatnonzero(roles == role)
        lines = [[], [], []]
        for point in ids:
            path = np.concatenate((initial[None, point], xyz[:, point]), 0)*1000
            for axis in range(3): lines[axis].extend(path[:, axis].tolist()+[None])
        figure.add_trace(go.Scatter3d(x=lines[0], y=lines[1], z=lines[2], mode="lines",
                         line={"color": color, "width": 2}, name=name))
        figure.add_trace(go.Scatter3d(x=initial[ids, 0]*1000, y=initial[ids, 1]*1000, z=initial[ids, 2]*1000,
                         mode="markers", marker={"color": color, "size": 3}, name=name+" at selected time"))
    frames = []
    for t, clock in enumerate(np.concatenate(([0.], times))):
        positions = initial if t == 0 else xyz[t-1]
        data = []
        for role in shown_roles:
            q = positions[roles == role]*1000
            data.append(go.Scatter3d(x=q[:, 0], y=q[:, 1], z=q[:, 2]))
        frames.append(go.Frame(name=str(t), data=data, traces=list(range(1, 2*len(shown_roles), 2))))
    figure.frames = frames
    figure.update_layout(title="Joint motion with fixed context/surface — initial camera coordinates (mm)",
        scene={"aspectmode": "data", "xaxis_title": "X (mm)", "yaxis_title": "Y (mm)", "zaxis_title": "Z (mm)"},
        sliders=[{"active": 0, "currentvalue": {"prefix": "Selected time: "}, "steps": [
            {"label": f"{clock:.3f}s", "method": "animate", "args": [[str(t)],
             {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}]}
            for t, clock in enumerate(np.concatenate(([0.], times)))]}])
    figure.write_html(str(folder/"trajectories.html"), include_plotlyjs=True, auto_play=False)


def video_info(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,time_base:frame=best_effort_timestamp_time", "-of", "json", str(path)])
    info = json.loads(raw); stream = info["streams"][0]
    fps_string = stream["r_frame_rate"]; fps = float(Fraction(fps_string)); tick = float(Fraction(stream["time_base"]))
    times = np.asarray([float(f["best_effort_timestamp_time"]) for f in info["frames"]]); times -= times[0]
    if len(times) < 2 or fps <= 0 or np.any(np.diff(times) <= 0): raise ValueError("Invalid video clock")
    if np.max(abs(times-np.arange(len(times))/fps)) > max(2*tick, 2e-6):
        raise ValueError("Source has variable timing; overlay stops rather than changing playback speed")
    return int(stream["width"]), int(stream["height"]), fps_string, times


def project(xyz, camera, intrinsics):
    q = xyz @ camera[:3, :3].T + camera[:3, 3]
    pixels = q @ intrinsics.T
    valid = np.isfinite(pixels).all(-1) & (q[:, 2] > 1e-6)
    xy = np.full((len(q), 2), np.nan)
    xy[valid] = pixels[valid, :2]/pixels[valid, 2:]
    return xy, valid


def overlay(folder):
    import cv2
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"): raise FileNotFoundError("Overlay requires FFmpeg and ffprobe")
    folder = Path(folder); report = read_json(folder/"prediction.json"); row = report["source"]
    if not row.get("record") or not row.get("video"):
        raise ValueError("This initial-only case has no recorded target video; use trajectories.html")
    with np.load(folder/"prediction.npz", allow_pickle=False) as p:
        xyz, ids, frames, roles = p["xyz_m"], p["selected_indices"], p["frame_indices"], p["roles"]
        initial, anchor, query_times = p["initial_xyz"], int(p["anchor_frame"]), p["times_s"]
    with np.load(row["record"], allow_pickle=False) as p:
        arrays = load_arrays(p, ("xy", "valid_3d", "visible"))
        xy = arrays["xy"][:, ids].copy()
        observed, visible = (arrays[k][:, ids].astype(bool) for k in ("valid_3d", "visible"))
        cameras, K, source_times = p["T_camera_from_reference"].copy(), p["K"].copy(), p["video_times_s"].copy()
        physical_times = p["times_s"].copy()
    width, height, fps, encoded_times = video_info(row["video"])
    if len(encoded_times) != len(xy) or not np.allclose(encoded_times, source_times-source_times[0], atol=2e-5):
        raise ValueError("Saved source video and record clocks disagree; no frame/time offset is guessed")
    if not np.allclose(physical_times[frames]-physical_times[anchor], query_times, atol=2e-5):
        raise ValueError("Predictions were not requested at native record times")
    if len(frames) != len(xyz) or np.any(frames <= anchor) or np.any(frames >= len(xy)):
        raise ValueError("Invalid frame mapping")
    mapping = {int(frame): i for i, frame in enumerate(frames)}
    if K.shape not in ((3, 3), (len(xy), 3, 3)): raise ValueError("Unsupported intrinsic matrix shape")
    temporary = folder/"overlay.part.mp4"; output = folder/"overlay.mp4"
    # Even padding affects only a possible final border pixel, never source geometry.
    ew, eh = width+width % 2, height+64+(height+64) % 2
    decode = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(row["video"]),
        "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    encode = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{ew}x{eh}", "-r", fps, "-i", "-", "-an", "-c:v", "libx264", "-threads", "1",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)], stdin=subprocess.PIPE)
    size = width*height*3
    try:
        for frame in range(len(xy)):
            raw = decode.stdout.read(size)
            if len(raw) != size: raise ValueError("Source video decode ended before its saved frame count")
            canvas = np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()
            def draw(points, use, color, solid=True):
                for uv in points[use & np.isfinite(points).all(-1)]:
                    if 0 <= uv[0] < width and 0 <= uv[1] < height:
                        cv2.circle(canvas, tuple(np.rint(uv).astype(int)), 3, color, -1 if solid else 1, cv2.LINE_AA)
            for role, (_, _, _, observed_color) in enumerate(COLORS):
                draw(xy[frame], observed[frame] & (visible[frame] | (role == 1)) & (roles == role),
                     observed_color, False)
            prediction = initial if frame == anchor else xyz[mapping[frame]] if frame in mapping else None
            if prediction is not None:
                uv, ok = project(prediction, cameras[frame], K if K.ndim == 2 else K[frame])
                for role, (_, _, predicted_color, _) in enumerate(COLORS):
                    draw(uv, ok & (roles == role), predicted_color)
            labeled = np.full((eh, ew, 3), 18, np.uint8); labeled[64:64+height, :width] = canvas
            for text, y in (("MOTION: magenta object / green gripper | FIXED: orange context / blue surface", 16),
                            ("Solid: model output (static roles fixed) | Hollow: original observed labels", 34),
                            (f"Source time {source_times[frame]:.3f}s | frame {frame+1}/{len(xy)} | original playback speed", 53)):
                cv2.putText(labeled, text, (7, y), cv2.FONT_HERSHEY_SIMPLEX, .38, (240, 240, 240), 1, cv2.LINE_AA)
            encode.stdin.write(labeled.tobytes())
        if decode.stdout.read(1): raise ValueError("Source contains more frames than the record")
        encode.stdin.close()
        if decode.wait() or encode.wait(): raise RuntimeError("FFmpeg overlay failed")
        temporary.replace(output)
    finally:
        for process in (decode, encode):
            if process.poll() is None: process.kill(); process.wait()
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    try: stream.close()
                    except OSError: pass
        temporary.unlink(missing_ok=True)
    _, _, output_fps, output_times = video_info(output)
    if output_fps != fps or len(output_times) != len(encoded_times) or not np.allclose(output_times, encoded_times, atol=2e-5):
        raise ValueError("Output playback clock differs from source")
    write_json(folder/"overlay.json", {"video": str(output), "frames": len(encoded_times), "fps": fps,
        "retimed": False, "unpredicted_frames_filled": False, "predicted_visibility_used_to_hide_points": False,
        'context_and_surface_xyz_fixed_at_anchor': True, 'original_observed_labels_preserved': True,
        "unknown_gripper_occlusion": "CAD gripper points can include hidden surfaces"})
    print("Video:", output, flush=True)
    return output
