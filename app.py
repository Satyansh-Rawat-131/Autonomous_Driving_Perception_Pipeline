import os
import tempfile
import cv2
import numpy as np
import streamlit as st
from perception.detector import ObjectDetector
from perception.lane_tracker import detect_lanes

st.set_page_config(page_title="AV Perception Pipeline", layout="wide")
st.title("Autonomous Driving Perception Dashboard")

# --- Sidebar Configuration ---
st.sidebar.header("1. Input Source")
input_mode = st.sidebar.radio(
    "Choose Input Method",
    ["Upload Photo / Video", "Built-in Demo Sample"],
)

uploaded_file = None
demo_choice = None

if input_mode == "Upload Photo / Video":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Dashcam Photo or Video",
        type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov"],
    )
else:
    demo_choice = st.sidebar.selectbox(
        "Select Sample Media",
        ["Demo Road Photo (demo_road.jpg)", "Demo Dashcam Video (demo_drive.mp4)"],
    )

st.sidebar.header("2. Pipeline Configuration")
conf_threshold = st.sidebar.slider("Detection Confidence", 0.20, 0.90, 0.45, 0.05)
enable_lanes = st.sidebar.checkbox("Enable Lane Tracking", value=True)
enable_objects = st.sidebar.checkbox("Enable Object & Distance Detection", value=True)


@st.cache_resource
def load_detector() -> ObjectDetector:
    return ObjectDetector("yolov8n.pt")


detector = load_detector()


def run_pipeline(frame: np.ndarray):
    """Processes a single BGR frame and returns both BGR (for saving) and RGB (for display)."""
    frame = cv2.resize(frame, (854, 480))
    detections = []
    warning = False

    if enable_lanes:
        frame = detect_lanes(frame)

    if enable_objects:
        frame, detections, warning = detector.process_frame(frame, conf_threshold)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame, rgb_frame, detections, warning


def render_telemetry(alert_slot, count_slot, table_slot, detections, warning):
    """Updates live telemetry metrics and warning banners."""
    if warning:
        alert_slot.error("⚠️ COLLISION WARNING: Object Too Close!")
    else:
        alert_slot.success("✅ Path Clear")

    count_slot.metric("Detected Road Agents", len(detections))
    if detections:
        table_slot.dataframe(detections, hide_index=True, use_container_width=True)
    else:
        table_slot.empty()


# --- Resolve Media Source ---
media_type = None   # "image" or "video"
image_bgr = None
video_path = None

if input_mode == "Upload Photo / Video" and uploaded_file is not None:
    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext in {"jpg", "jpeg", "png", "webp"}:
        media_type = "image"
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        media_type = "video"
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
        tfile.write(uploaded_file.read())
        tfile.flush()
        video_path = tfile.name

elif input_mode == "Built-in Demo Sample":
    if "Photo" in demo_choice:
        sample_path = os.path.join("samples", "demo_road.jpg")
        if os.path.exists(sample_path):
            media_type = "image"
            image_bgr = cv2.imread(sample_path)
        else:
            st.warning(f"Missing `{sample_path}`. Place a road image in the `samples/` folder.")
    else:
        sample_path = os.path.join("samples", "demo_drive.mp4")
        if os.path.exists(sample_path):
            media_type = "video"
            video_path = sample_path
        else:
            st.warning(f"Missing `{sample_path}`. Place a dashcam clip in the `samples/` folder.")


# --- Main Execution & Export ---
if media_type is not None:
    col1, col2 = st.columns([3, 1])
    frame_placeholder = col1.empty()
    download_placeholder = col1.empty()

    with col2:
        st.subheader("Live Telemetry")
        alert_placeholder = st.empty()
        count_metric = st.empty()
        table_placeholder = st.empty()

    if media_type == "image":
        if image_bgr is not None:
            out_bgr, out_rgb, detections, warning = run_pipeline(image_bgr)
            frame_placeholder.image(out_rgb, channels="RGB", use_container_width=True)
            render_telemetry(alert_placeholder, count_metric, table_placeholder, detections, warning)

            # Encode annotated image to PNG bytes for download
            success, encoded_img = cv2.imencode(".png", out_bgr)
            if success:
                download_placeholder.download_button(
                    label="⬇️ Download Annotated Image (PNG)",
                    data=encoded_img.tobytes(),
                    file_name="annotated_perception.png",
                    mime="image/png",
                )
        else:
            st.error("Could not read the image file.")

    elif media_type == "video" and video_path is not None:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

        # Prepare temporary output video writer
        out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_path = out_temp.name
        out_temp.close()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (854, 480))

        stop_button = st.sidebar.button("Stop Processing")

        while cap.isOpened() and not stop_button:
            ret, frame = cap.read()
            if not ret:
                break

            out_bgr, out_rgb, detections, warning = run_pipeline(frame)
            writer.write(out_bgr)

            frame_placeholder.image(out_rgb, channels="RGB", use_container_width=True)
            render_telemetry(alert_placeholder, count_metric, table_placeholder, detections, warning)

        cap.release()
        writer.release()

        # Offer the processed video for download once playback finishes or stops
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            with open(out_path, "rb") as video_file:
                download_placeholder.download_button(
                    label="⬇️ Download Processed Video (MP4)",
                    data=video_file.read(),
                    file_name="annotated_perception.mp4",
                    mime="video/mp4",
                )
else:
    st.info("Select **Built-in Demo Sample** in the sidebar or upload your own road photo/video to start.")