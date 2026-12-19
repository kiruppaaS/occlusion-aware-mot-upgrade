import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Occlusion-Aware Multi-Object Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Occlusion-Aware Multi-Object Tracking")
st.caption("YOLO detection + BoT-SORT tracking + experimental visibility-aware analysis")

st.warning(
    "Research limitation: this implementation uses an occlusion-aware visibility "
    "estimate and BoT-SORT with appearance ReID. It is NOT an exact implementation "
    "of the paper's reduced-Palm EPoD derivation or MBM-PRO / MBM-ESO filter."
)

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)


def intersection_area(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_area(box):
    return max(1.0, float(box[2]) - float(box[0])) * max(
        1.0, float(box[3]) - float(box[1])
    )


def union_covered_area(target, other_boxes):
    """Approximate union area of intersections, avoiding double-counting overlaps."""
    x1, y1, x2, y2 = [float(v) for v in target]
    if x2 <= x1 or y2 <= y1:
        return 0.0

    # Pixel-grid approximation, capped for runtime.
    scale = min(1.0, 160.0 / max(x2 - x1, y2 - y1, 1.0))
    w = max(1, int(np.ceil((x2 - x1) * scale)))
    h = max(1, int(np.ceil((y2 - y1) * scale)))
    mask = np.zeros((h, w), dtype=np.uint8)

    for other in other_boxes:
        ix1 = max(x1, float(other[0]))
        iy1 = max(y1, float(other[1]))
        ix2 = min(x2, float(other[2]))
        iy2 = min(y2, float(other[3]))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        ax1 = max(0, min(w, int((ix1 - x1) * scale)))
        ay1 = max(0, min(h, int((iy1 - y1) * scale)))
        ax2 = max(0, min(w, int(np.ceil((ix2 - x1) * scale))))
        ay2 = max(0, min(h, int(np.ceil((iy2 - y1) * scale))))
        mask[ay1:ay2, ax1:ax2] = 1

    return float(mask.mean())


def expected_pod_mc(box, other_boxes, samples=20, base_pd=0.90, seed=7):
    """
    Practical Monte-Carlo visibility proxy.
    It is not the paper's reduced-Palm expectation.
    """
    rng = np.random.default_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(2.0, x2 - x1), max(2.0, y2 - y1)
    values = []

    for _ in range(samples):
        dx = rng.normal(0, 0.02 * w)
        dy = rng.normal(0, 0.02 * h)
        scale = float(np.clip(rng.normal(1.0, 0.02), 0.90, 1.10))
        cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        jittered = [
            cx - w * scale / 2, cy - h * scale / 2,
            cx + w * scale / 2, cy + h * scale / 2
        ]
        covered_fraction = union_covered_area(jittered, other_boxes)
        values.append(base_pd * (1.0 - covered_fraction))

    return float(np.mean(values))


def extract_detections(result):
    detections = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    ids_obj = result.boxes.id
    ids = ids_obj.cpu().numpy().astype(int) if ids_obj is not None else [-1] * len(xyxy)

    for box, conf, cls_id, track_id in zip(xyxy, confs, classes, ids):
        detections.append({
            "box": box.astype(float),
            "confidence": float(conf),
            "class_id": int(cls_id),
            "track_id": int(track_id)
        })
    return detections


uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)

with st.sidebar:
    st.header("Tracking settings")
    model_name = st.selectbox("YOLO model", ["yolo11n.pt", "yolov8n.pt"])
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.30, 0.05)
    base_pd = st.slider("Base detection probability", 0.10, 1.00, 0.90, 0.05)
    mc_samples = st.slider("Monte Carlo samples", 5, 60, 20, 5)
    max_frames = st.number_input(
        "Maximum frames (0 = entire video)", min_value=0, value=500, step=100
    )
    st.caption("BoT-SORT settings are stored in botsort_occlusion.yaml.")

if uploaded is not None:
    st.video(uploaded)

    if st.button("▶ Run occlusion-aware tracking", type="primary"):
        progress = st.progress(0)
        status = st.empty()
        suffix = Path(uploaded.name).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            input_path = tmp.name

        output_path = str(Path(tempfile.gettempdir()) / "occlusion_aware_output.mp4")
        csv_path = str(Path(tempfile.gettempdir()) / "occlusion_aware_results.csv")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("Could not open this video. Please try another video.")
            os.remove(input_path)
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = min(total_frames, int(max_frames)) if max_frames > 0 else total_frames

        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

        try:
            model = load_model(model_name)
            rows = []
            frame_index = 0
            unique_ids = set()

            while True:
                ok, frame = cap.read()
                if not ok or (max_frames > 0 and frame_index >= int(max_frames)):
                    break

                # BoT-SORT adds camera-motion compensation and can use ReID.
                result = model.track(
                    frame,
                    persist=True,
                    tracker="botsort_occlusion.yaml",
                    conf=confidence,
                    verbose=False
                )[0]

                detections = extract_detections(result)
                all_boxes = [d["box"] for d in detections]
                annotated = frame.copy()

                for det in detections:
                    box = det["box"]
                    others = [
                        other for other in all_boxes
                        if not np.array_equal(other, box)
                    ]
                    pod = expected_pod_mc(
                        box, others, samples=mc_samples,
                        base_pd=base_pd,
                        seed=frame_index * 1009 + max(det["track_id"], 0)
                    )
                    occ = float(np.clip(1.0 - pod / max(base_pd, 1e-8), 0, 1))

                    x1, y1, x2, y2 = [int(v) for v in box]
                    tid = det["track_id"]
                    class_name = model.names.get(det["class_id"], str(det["class_id"]))
                    if tid >= 0:
                        unique_ids.add(tid)

                    if occ >= 0.50:
                        state = "HIGH OCCLUSION"
                        color = (0, 80, 255)
                    elif occ >= 0.20:
                        state = "PARTIAL OCCLUSION"
                        color = (0, 180, 255)
                    else:
                        state = "VISIBLE"
                        color = (50, 200, 70)

                    label = f"ID {tid} | {class_name} | PoD~{pod:.2f} | {state}"
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        annotated, label, (x1, max(20, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
                    )

                    rows.append({
                        "frame": frame_index,
                        "track_id": tid,
                        "class": class_name,
                        "detector_confidence": round(det["confidence"], 4),
                        "estimated_expected_PoD": round(pod, 4),
                        "estimated_occlusion_ratio": round(occ, 4),
                        "visibility_state": state
                    })

                writer.write(annotated)
                frame_index += 1
                if limit > 0:
                    progress.progress(min(frame_index / limit, 1.0))
                status.write(f"Processed {frame_index} frames")

            cap.release()
            writer.release()

            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)

            st.success("Tracking completed.")
            a, b, c = st.columns(3)
            a.metric("Frames processed", frame_index)
            b.metric("Unique track IDs", len(unique_ids))
            c.metric("Detection records", len(df))

            st.subheader("Processed video")
            st.video(output_path)

            with open(output_path, "rb") as f:
                st.download_button(
                    "⬇ Download processed video", f,
                    file_name="occlusion_aware_tracking.mp4",
                    mime="video/mp4"
                )
            with open(csv_path, "rb") as f:
                st.download_button(
                    "⬇ Download tracking CSV", f,
                    file_name="occlusion_aware_tracking.csv",
                    mime="text/csv"
                )

            if not df.empty:
                st.subheader("Tracking analytics")
                left, right = st.columns(2)
                with left:
                    counts = (
                        df[df.track_id >= 0]
                        .groupby("track_id").size()
                        .reset_index(name="detections")
                    )
                    st.plotly_chart(
                        px.bar(counts, x="track_id", y="detections",
                               title="Detections per track ID"),
                        use_container_width=True
                    )
                with right:
                    st.plotly_chart(
                        px.histogram(df, x="estimated_expected_PoD",
                                     title="Approximate PoD distribution"),
                        use_container_width=True
                    )
                st.dataframe(df.head(200), use_container_width=True)

        except Exception as exc:
            st.error(f"Processing failed: {exc}")
        finally:
            cap.release()
            writer.release()
            if os.path.exists(input_path):
                os.remove(input_path)
else:
    st.markdown(
        "### How to use\n"
        "1. Upload a short video.\n"
        "2. Select the detector and confidence threshold.\n"
        "3. Click **Run occlusion-aware tracking**.\n"
        "4. View the processed video and download the CSV."
    )
