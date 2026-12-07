
import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import math
import av
import os
import threading

from datetime import datetime
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from streamlit_autorefresh import st_autorefresh

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Exam Attention Monitoring",
    page_icon="👁️",
    layout="wide"
)

st.title("AI Exam Attention Monitoring System")

st.markdown(
    "An intelligent computer vision system for monitoring "
    "observable facial behaviours during online examinations."
)

st.divider()


# =========================================
# Adding BackGround Image
#=========================================


import base64

def set_background(image_file):

    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url(
                "data:image/webp;base64,{encoded}"
            );
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stMain"] {{
            background: rgba(255, 255, 255, 0.78);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


set_background(
    r"C:\Users\shrut\Downloads\AI-Powered Online Exam Monitoring.webp"
)


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "face_landmarker.task"
)

# Time thresholds in seconds

EYE_CLOSED_TIME = 3
HEAD_AWAY_TIME = 2
GAZE_AWAY_TIME = 2
FACE_MISSING_TIME = 5
MULTIPLE_FACE_TIME = 2

# EAR threshold

EAR_THRESHOLD = 0.20

# Head pose thresholds

YAW_THRESHOLD = 15
PITCH_THRESHOLD = 15


# ==========================================
# 3. SHARED EVENT STORAGE
# ==========================================

@st.cache_resource
def get_shared_event_storage():
    return {
        "events": [],
        "lock": threading.Lock()
    }


_shared_event_storage = get_shared_event_storage()
event_logs = _shared_event_storage["events"]
event_lock = _shared_event_storage["lock"]


def log_events(events):
    with event_lock:
        for event in events:
            event_logs.append({
                "Event": event,
                "Date": datetime.now().strftime("%Y-%m-%d"),
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Timestamp": time.time()
            })


def get_event_logs():
    with event_lock:
        return list(event_logs)


# ==========================================
# 4. EYE ASPECT RATIO
# ==========================================

def left_aspect_ratio(landmarks):

    p1 = (landmarks[33].x, landmarks[33].y)
    p4 = (landmarks[133].x, landmarks[133].y)

    a = math.dist(p1, p4)

    p2 = (landmarks[160].x, landmarks[160].y)
    p6 = (landmarks[144].x, landmarks[144].y)

    b = math.dist(p2, p6)

    p3 = (landmarks[158].x, landmarks[158].y)
    p5 = (landmarks[153].x, landmarks[153].y)

    c = math.dist(p3, p5)

    return (b + c) / (2 * a)


def right_aspect_ratio(landmarks):

    p1 = (landmarks[362].x, landmarks[362].y)
    p4 = (landmarks[263].x, landmarks[263].y)

    a = math.dist(p1, p4)

    p2 = (landmarks[384].x, landmarks[384].y)
    p6 = (landmarks[381].x, landmarks[381].y)

    b = math.dist(p2, p6)

    p3 = (landmarks[387].x, landmarks[387].y)
    p5 = (landmarks[373].x, landmarks[373].y)

    c = math.dist(p3, p5)

    return (b + c) / (2 * a)


def eye_aspect_ratio(landmarks):

    left_ear = left_aspect_ratio(landmarks)
    right_ear = right_aspect_ratio(landmarks)

    return (left_ear + right_ear) / 2


def eye_status(landmarks):

    ear = eye_aspect_ratio(landmarks)

    if ear < EAR_THRESHOLD:
        status = "Eyes Closed"
    else:
        status = "Eyes Open"

    return ear, status


# ==========================================
# 5. HEAD POSE DETECTION
# ==========================================

def head_pose(results):

    matrix = np.array(
        results.facial_transformation_matrixes[0]
    )

    rotation_matrix = matrix[:3, :3]

    sy = math.sqrt(
        rotation_matrix[0, 0] ** 2 +
        rotation_matrix[1, 0] ** 2
    )

    pitch = math.atan2(
        rotation_matrix[2, 1],
        rotation_matrix[2, 2]
    )

    yaw = math.atan2(
        -rotation_matrix[2, 0],
        sy
    )

    roll = math.atan2(
        rotation_matrix[1, 0],
        rotation_matrix[0, 0]
    )

    pitch = np.degrees(pitch)
    yaw = np.degrees(yaw)
    roll = np.degrees(roll)

    return pitch, yaw, roll


def head_direction(pitch, yaw):

    if yaw < -YAW_THRESHOLD:
        direction = "Looking Right"

    elif yaw > YAW_THRESHOLD:
        direction = "Looking Left"

    elif pitch < -PITCH_THRESHOLD:
        direction = "Looking Down"

    elif pitch > PITCH_THRESHOLD:
        direction = "Looking Up"

    else:
        direction = "Looking Straight"

    return direction


# ==========================================
# 6. GAZE DIRECTION DETECTION
# ==========================================

def gaze_direction(landmarks):

    left_eye_inner = landmarks[133].x
    left_eye_outer = landmarks[33].x
    left_iris_center = landmarks[468].x

    right_eye_inner = landmarks[362].x
    right_eye_outer = landmarks[263].x
    right_iris_center = landmarks[473].x

    left_width = left_eye_inner - left_eye_outer
    right_width = right_eye_outer - right_eye_inner

    if abs(left_width) < 1e-6 or abs(right_width) < 1e-6:
        return 0.5, "Looking Center"

    left_gaze = (
        (left_iris_center - left_eye_outer) / left_width
    )

    right_gaze = (
        (right_iris_center - right_eye_inner) / right_width
    )

    avg_gaze = (left_gaze + right_gaze) / 2

    if avg_gaze < 0.35:
        gaze = "Looking Left"

    elif avg_gaze > 0.65:
        gaze = "Looking Right"

    else:
        gaze = "Looking Center"

    return avg_gaze, gaze


# ==========================================
# 7. FACE MONITORING
# ==========================================

def face_monitoring(results):

    face_count = len(results.face_landmarks)

    if face_count == 0:
        status = "No Face Detected"

    elif face_count == 1:
        status = "Single Face Detected"

    else:
        status = "Multiple Faces Detected"

    return face_count, status


# ==========================================
# 8. VIDEO PROCESSOR
# ==========================================

class VideoProcessor(VideoProcessorBase):

    def __init__(self):

        options = python.BaseOptions(
            model_asset_path=MODEL_PATH
        )

        final_options = vision.FaceLandmarkerOptions(
            base_options=options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True
        )

        self.detector = vision.FaceLandmarker.create_from_options(
            final_options
        )

        self.last_timestamp = 0

        # Event timers

        self.event_start_times = {
            "eye": None,
            "head": None,
            "gaze": None,
            "missing": None,
            "multiple": None
        }

        # Prevent repeated logging of an ongoing event

        self.active_events = set()

        # Latest frame metrics shared with the main-page metrics panel
        self.metrics_lock = threading.Lock()
        self.latest_metrics = {
            "face_count": 0,
            "face_status": "Waiting",
            "ear": None,
            "eye_status": "Waiting",
            "head_direction": "Waiting",
            "gaze_direction": "Waiting",
            "events": [],
            "total_events": 0,
            "updated_at": None
        }

    # ======================================
    # 9. TIME-BASED EVENT DETECTION
    # ======================================

    def detect_attention_events(
        self,
        face_count,
        eye_status_value,
        head_direction_value,
        gaze_direction_value,
        current_time
    ):

        events = []

        conditions = {
            "Prolonged Eye Closure": (
                "eye",
                face_count == 1 and eye_status_value == "Eyes Closed",
                EYE_CLOSED_TIME
            ),

            "Head Turned Away": (
                "head",
                face_count == 1 and head_direction_value != "Looking Straight",
                HEAD_AWAY_TIME
            ),

            "Gaze Deviation": (
                "gaze",
                face_count == 1 and gaze_direction_value in [
                    "Looking Left",
                    "Looking Right"
                ],
                GAZE_AWAY_TIME
            ),

            "Candidate Not Visible": (
                "missing",
                face_count == 0,
                FACE_MISSING_TIME
            ),

            "Multiple Faces Detected": (
                "multiple",
                face_count > 1,
                MULTIPLE_FACE_TIME
            )
        }

        current_events = set()

        for event_name, (timer_key, condition, threshold) in conditions.items():

            if condition:

                if self.event_start_times[timer_key] is None:

                    self.event_start_times[timer_key] = current_time

                elapsed = (
                    current_time -
                    self.event_start_times[timer_key]
                )

                if elapsed >= threshold:
                    current_events.add(event_name)

            else:

                self.event_start_times[timer_key] = None

        # Log only newly activated events

        new_events = current_events - self.active_events

        if new_events:

            events = sorted(new_events)
            log_events(events)

        self.active_events = current_events

        return sorted(current_events)

    # ======================================
    # 10. LIVE VIDEO PROCESSING
    # ======================================

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        rgb_image = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        timestamp_ms = max(
            int(time.monotonic() * 1000),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp_ms

        results = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        face_count, face_status = face_monitoring(results)

        current_time = time.monotonic()

        ear = None
        eye_status_value = "Not Available"

        pitch = None
        yaw = None
        roll = None

        head_direction_value = "Not Available"
        gaze_value = None
        gaze_direction_value = "Not Available"

        # ==================================
        # 11. FACIAL FEATURE EXTRACTION
        # ==================================

        if face_count == 1:

            landmarks = results.face_landmarks[0]

            # Facial landmarks are used for calculations only.
            # No green landmark points are drawn on the webcam frame.

            # Eye tracking

            ear, eye_status_value = eye_status(landmarks)

            # Head pose

            if results.facial_transformation_matrixes:

                pitch, yaw, roll = head_pose(results)

                head_direction_value = head_direction(
                    pitch,
                    yaw
                )

            # Gaze tracking

            gaze_value, gaze_direction_value = gaze_direction(
                landmarks
            )

        # ==================================
        # 12. ATTENTION EVENT DETECTION
        # ==================================

        events = self.detect_attention_events(
            face_count,
            eye_status_value,
            head_direction_value,
            gaze_direction_value,
            current_time
        )

        # Publish the newest metrics for the Streamlit interface.
        with self.metrics_lock:
            self.latest_metrics = {
                "face_count": face_count,
                "face_status": face_status,
                "ear": ear,
                "eye_status": eye_status_value,
                "head_direction": head_direction_value,
                "gaze_direction": gaze_direction_value,
                "events": list(events),
                "total_events": len(get_event_logs()),
                "updated_at": datetime.now().strftime("%H:%M:%S")
            }

        # ==================================
        # 13. DISPLAY INFORMATION
        # ==================================

        cv2.putText(
            img,
            f"Face Count: {face_count}",
            (25, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (120, 255, 120),
            2
        )

        if ear is not None:

            cv2.putText(
                img,
                f"Eye Status: {eye_status_value}",
                (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                f"Head: {head_direction_value}",
                (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            cv2.putText(
                img,
                f"Gaze: {gaze_direction_value}",
                (25, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        else:

            cv2.putText(
                img,
                face_status,
                (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        if events:

            cv2.putText(
                img,
                "Event: " + ", ".join(events),
                (25, img.shape[0] - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


# ==========================================
# 14. LIVE VIDEO + METRICS EVALUATION (50:50)
# ==========================================

st.divider()
st.subheader("Live Examination Monitoring")

# Refresh the page every second so the metrics panel and report update live.
st_autorefresh(
    interval=1000,
    key="live_exam_monitoring_refresh"
)

video_col, metrics_col = st.columns([1, 1], gap="large")

# ==========================================
# LEFT SIDE - LIVE CAMERA
# ==========================================

with video_col:
    st.markdown("### Live Camera")

    webrtc_ctx = webrtc_streamer(
        key="exam-monitor",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if webrtc_ctx.state.playing:
        st.success("Monitoring is Active")
    else:
        st.info("Monitoring is waiting. Start the webcam.")

# ==========================================
# RIGHT SIDE - LIVE METRICS EVALUATION
# ==========================================

with metrics_col:
    st.markdown("### Live Metrics Evaluation")

    processor = webrtc_ctx.video_processor

    if webrtc_ctx.state.playing and processor is not None:
        with processor.metrics_lock:
            live = dict(processor.latest_metrics)

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Face Count", live["face_count"])
        metric_col2.metric("Total Events", live["total_events"])

        ear_value = live["ear"]
        st.metric(
            "Eye Aspect Ratio (EAR)",
            f"{ear_value:.3f}" if ear_value is not None else "N/A"
        )

        st.markdown("**Eye Status**")
        if live["eye_status"] == "Eyes Open":
            st.success(live["eye_status"])
        elif live["eye_status"] == "Eyes Closed":
            st.warning(live["eye_status"])
        else:
            st.info(live["eye_status"])

        st.markdown("**Head Direction**")
        st.info(live["head_direction"])

        st.markdown("**Gaze Direction**")
        st.info(live["gaze_direction"])

        st.markdown("**Current Alerts**")
        if live["events"]:
            for event in live["events"]:
                st.warning(f"{event}")
        else:
            st.success("No Active Alerts")

        if live["updated_at"]:
            st.caption(f"Last updated: {live['updated_at']}")

    else:
        st.info("Live metrics will appear here when webcam monitoring starts.")
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Face Count", 0)
        metric_col2.metric("Total Events", len(get_event_logs()))
        st.metric("Eye Aspect Ratio (EAR)", "N/A")
        st.write("**Eye Status:** Waiting")
        st.write("**Head Direction:** Waiting")
        st.write("**Gaze Direction:** Waiting")
        st.info("Current alerts will appear when monitoring starts.")


# ==========================================
# 15. EXAMINATION MONITORING DASHBOARD
# ==========================================

st.divider()
st.subheader("Examination Monitoring Dashboard")

event_df = pd.DataFrame(get_event_logs())

if not event_df.empty:
    # 1. Total Events
    total_events = len(event_df)

    # 2. Event Categories and counts
    event_counts = event_df["Event"].value_counts()
    unique_events = event_df["Event"].nunique()

    # 3. Most Frequent Event
    most_common_event = event_counts.index[0]

    # 4. Average per Category
    average_per_category = round(event_counts.mean(), 2)

    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
    summary_col1.metric("Total Events", total_events, help="Total number of detected events")
    summary_col2.metric("Event Categories", unique_events, help="Number of different event types")
    summary_col3.metric("Most Frequent Event", most_common_event, help="Most commonly detected event")
    summary_col4.metric("Average per Category", average_per_category, help="Average event count per category")

    # 5. Event Distribution
    st.markdown("### Event Distribution")
    st.bar_chart(
        event_counts,
        x_label="Event Type",
        y_label="Number of Occurrences"
    )

    # 6. Event History
    st.markdown("### Event History")
    display_df = event_df.sort_values("Timestamp", ascending=False)
    st.dataframe(
        display_df[["Event", "Date", "Time"]],
        use_container_width=True,
        hide_index=True
    )

    # 7. Download Report
    st.markdown("### Download Examination Report")
    csv_data = display_df[["Event", "Date", "Time"]].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Examination Report (CSV)",
        data=csv_data,
        file_name="AI_Exam_Monitoring_Report.csv",
        mime="text/csv"
    )

else:
    st.info("No monitoring events recorded yet. Start webcam monitoring to begin.")

    empty_col1, empty_col2, empty_col3, empty_col4 = st.columns(4)
    empty_col1.metric("Total Events", 0, help="Total number of detected events")
    empty_col2.metric("Event Categories", 0, help="Number of different event types")
    empty_col3.metric("Most Frequent Event", "None", help="Most commonly detected event")
    empty_col4.metric("Average per Category", 0, help="Average event count per category")

    st.markdown("### Event Distribution")
    st.info("The event distribution chart will appear after an event is detected.")

    st.markdown("### Event History")
    st.info("No event history available yet.")

    st.markdown("### Download Examination Report")
    st.caption("The CSV report will be available after monitoring events are recorded.")


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.caption(
    "This application identifies observable facial behaviour "
    "signals for human review. Gaze and head-pose estimates "
    "are approximate and do not establish cheating, attention "
    "or misconduct."
)
