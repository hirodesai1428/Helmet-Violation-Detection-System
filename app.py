import os
import re
import csv
import tempfile
from pathlib import Path
from datetime import datetime

import cv2  # pyright: ignore[reportMissingImports]
import numpy as np
import pandas as pd
import streamlit as st  # pyright: ignore[reportMissingImports]
from PIL import Image
from ultralytics import YOLO  # pyright: ignore[reportMissingImports]
from paddleocr import PaddleOCR  # pyright: ignore[reportMissingImports]

# Paddle settings for this computer
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

# -------------------- APP SETUP --------------------
st.set_page_config(page_title="Helmet Violation Detector", layout="centered")
st.title("Helmet and Number Plate Detector")

MODEL_PATH = "yolo26/best.pt"
CSV_PATH = Path(__file__).resolve().parent / "helmet_violations.csv"

# Video settings: adjust these if needed
YOLO_CONFIDENCE = 0.20
NO_HELMET_CONFIDENCE = 0.25
OCR_EVERY_N_FRAMES = 3
REQUIRED_PLATE_READS = 3
EVIDENCE_TTL_FRAMES = 20


# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


@st.cache_resource
def load_ocr():
    return PaddleOCR(
        lang="en",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )


model = load_model()
ocr_reader = load_ocr()


# -------------------- NUMBER PLATE OCR --------------------
def normalize_plate_text(text):
    """Keep likely Indian private vehicle plate formats; reject fragments like H."""
    text = re.sub(r"[^A-Z0-9]", "", str(text).upper())

    # Examples: GJ01AB1234, PB43C7737
    if re.fullmatch(r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}", text):
        return text
    return ""


def read_number_plate(plate_crop):
    if plate_crop is None or plate_crop.size == 0:
        return "", None

    # Enlarge the crop and improve contrast a little.
    enlarged = cv2.resize(
        plate_crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC
    )
    gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    ocr_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    results = list(ocr_reader.predict(ocr_image))
    text_parts = []

    for result in results:
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])

        for raw_text, score in zip(texts, scores):
            cleaned = re.sub(r"[^A-Z0-9]", "", str(raw_text).upper())
            print(f"OCR text={raw_text!r}, cleaned={cleaned}, confidence={float(score):.2f}")

            # Ignore low-confidence fragments.
            if float(score) >= 0.35 and cleaned:
                text_parts.append(cleaned)

    # OCR may return a plate in one piece or several text pieces.
    combined_text = "".join(text_parts)
    plate_number = normalize_plate_text(combined_text)

    if not plate_number:
        for part in text_parts:
            plate_number = normalize_plate_text(part)
            if plate_number:
                break

    print("Validated plate:", plate_number or "Could not read plate")
    return plate_number, enlarged


# -------------------- CSV FUNCTIONS --------------------
def load_violation_data():
    columns = ["Date", "Time", "Number Plate", "Image Name", "Violation"]

    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=columns)

    try:
        data = pd.read_csv(CSV_PATH)
        for column in columns:
            if column not in data.columns:
                data[column] = ""
        return data[columns]
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)


def save_violation_to_csv(plate_number, image_name):
    plate_number = normalize_plate_text(plate_number)
    if not plate_number:
        return False

    # Do not save the same plate twice.
    existing_data = load_violation_data()
    existing_plates = set(existing_data["Number Plate"].astype(str).str.upper())
    if plate_number in existing_plates:
        print(f"{plate_number} is already in the CSV.")
        return False

    file_exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
    now = datetime.now()

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Date", "Time", "Number Plate", "Image Name", "Violation"])
        writer.writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            plate_number,
            image_name,
            "No Helmet",
        ])

    print(f"Saved violation: {plate_number}")
    return True


def refresh_violation_table(table):
    table.dataframe(load_violation_data(), use_container_width=True, hide_index=True)


# -------------------- DETECTION HELPERS --------------------
def get_detections(result, frame_width, frame_height, confidence_limit=0.0):
    """Convert YOLO boxes into simple dictionaries grouped by class."""
    detections = {"bike": [], "helmet": [], "no-helmet": [], "number-plate": []}

    for box in result.boxes:
        confidence = float(box.conf[0])
        if confidence < confidence_limit:
            continue

        class_id = int(box.cls[0])
        class_name = str(model.names[class_id]).lower().strip()
        class_name = class_name.replace("_", "-").replace(" ", "-")
        if class_name == "nohelmet":
            class_name = "no-helmet"
        if class_name == "numberplate":
            class_name = "number-plate"
        if class_name not in detections:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 = max(0, min(x1, frame_width))
        y1 = max(0, min(y1, frame_height))
        x2 = max(0, min(x2, frame_width))
        y2 = max(0, min(y2, frame_height))

        track_id = int(box.id[0]) if box.id is not None else None
        detections[class_name].append({
            "box": (x1, y1, x2, y2),
            "confidence": confidence,
            "track_id": track_id,
        })

    return detections


def center_inside(box, outer_box):
    x1, y1, x2, y2 = box
    ox1, oy1, ox2, oy2 = outer_box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return ox1 <= center_x <= ox2 and oy1 <= center_y <= oy2


def crop_box(frame, detection):
    x1, y1, x2, y2 = detection["box"]
    return frame[y1:y2, x1:x2]


def show_detected_image(frame, result):
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(annotated_rgb, caption="Detection Result", use_container_width=True)


# -------------------- IMAGE DETECTION --------------------
def detect_image(image, image_name, table):
    frame = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    result = model(frame, verbose=False)[0]
    height, width = frame.shape[:2]
    detections = get_detections(result, width, height)

    no_helmet_found = len(detections["no-helmet"]) > 0
    plate_boxes = detections["number-plate"]

    if no_helmet_found:
        st.warning("No-helmet detection found.")
        if not plate_boxes:
            st.warning("No number plate was detected.")
        else:
            for plate in plate_boxes:
                plate_crop = crop_box(frame, plate)
                plate_number, ocr_image = read_number_plate(plate_crop)

                if plate_number:
                    st.success(f"Detected plate: {plate_number}")
                    if save_violation_to_csv(plate_number, image_name):
                        st.info("Violation saved to helmet_violations.csv")
                        refresh_violation_table(table)
                    else:
                        st.info("Plate was already saved, or the text was invalid.")
                else:
                    st.warning("No-helmet detected, but OCR could not confirm the plate.")

                if ocr_image is not None:
                    st.image(ocr_image, caption="Enlarged image sent to OCR", width=400)
    else:
        st.success("No no-helmet detection found in this image.")

    show_detected_image(frame, result)


# -------------------- VIDEO DETECTION --------------------
def detect_video(video_bytes, file_name, table):
    # Use the uploaded file's extension so OpenCV can identify the format.
    suffix = Path(file_name).suffix or ".mp4"
    temp_path = None
    cap = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            st.error("Could not open this video file.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_view = st.empty()
        status_view = st.empty()
        progress_view = st.empty()
        progress_bar = st.progress(0)

        frame_number = 0
        # Keep recent evidence and OCR reads for each tracked bike.
        bike_memory = {}
        saved_track_ids = set()

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1
            height, width = frame.shape[:2]

            result = model.track(
                frame,
                persist=True,
                conf=YOLO_CONFIDENCE,
                tracker="botsort.yaml",
                verbose=False,
            )[0]
            detections = get_detections(result, width, height, YOLO_CONFIDENCE)

            for bike in detections["bike"]:
                bike_id = bike["track_id"]
                if bike_id is None:
                    continue

                bike_box = bike["box"]
                memory = bike_memory.setdefault(bike_id, {
                    "last_no_helmet": -10000,
                    "last_plate_frame": -10000,
                    "plate_crop": None,
                    "plate_reads": [],
                    "saved": False,
                })

                # Look for helmet/no-helmet detections inside this bike box.
                helmets_inside = [
                    item for item in detections["helmet"]
                    if center_inside(item["box"], bike_box)
                ]
                no_helmets_inside = [
                    item for item in detections["no-helmet"]
                    if center_inside(item["box"], bike_box)
                    and item["box"][1] > 2
                ]
                plates_inside = [
                    item for item in detections["number-plate"]
                    if center_inside(item["box"], bike_box)
                ]

                best_helmet_conf = max(
                    (item["confidence"] for item in helmets_inside), default=0
                )
                best_no_helmet_conf = max(
                    (item["confidence"] for item in no_helmets_inside), default=0
                )

                # Remember no-helmet evidence for a short time.
                if (best_no_helmet_conf >= NO_HELMET_CONFIDENCE
                        and best_no_helmet_conf > best_helmet_conf):
                    memory["last_no_helmet"] = frame_number

                # Remember the clearest recent plate crop.
                if plates_inside:
                    best_plate = max(plates_inside, key=lambda item: item["confidence"])
                    plate_crop = crop_box(frame, best_plate)
                    if plate_crop.size > 0:
                        memory["plate_crop"] = plate_crop.copy()
                        memory["last_plate_frame"] = frame_number

                no_helmet_recent = (
                    frame_number - memory["last_no_helmet"] <= EVIDENCE_TTL_FRAMES
                )
                plate_recent = (
                    memory["plate_crop"] is not None
                    and frame_number - memory["last_plate_frame"] <= EVIDENCE_TTL_FRAMES
                )

                # Continue only when both pieces of evidence were recently seen.
                if not (no_helmet_recent and plate_recent):
                    continue
                if frame_number % OCR_EVERY_N_FRAMES != 0:
                    continue

                plate_number, _ = read_number_plate(memory["plate_crop"])
                if not plate_number:
                    status_view.warning(
                        f"Bike {bike_id}: no-helmet evidence found; retrying plate OCR..."
                    )
                    continue

                memory["plate_reads"].append(plate_number)
                memory["plate_reads"] = memory["plate_reads"][-10:]

                # Pick the plate text seen most often for this bike.
                counts = {}
                for read in memory["plate_reads"]:
                    counts[read] = counts.get(read, 0) + 1
                best_text = max(counts, key=lambda text: counts[text])
                best_count = counts[best_text]

                status_view.warning(
                    f"No Helmet | Bike ID: {bike_id} | OCR: {plate_number} | "
                    f"Most common: {best_text} ({best_count} reads)"
                )

                if best_count >= REQUIRED_PLATE_READS and not memory["saved"]:
                    was_saved = save_violation_to_csv(
                        best_text, f"video_frame_{frame_number}_bike_{bike_id}"
                    )
                    memory["saved"] = True
                    saved_track_ids.add(bike_id)
                    if was_saved:
                        st.success(f"Saved violation for bike {bike_id}: {best_text}")
                        refresh_violation_table(table)
                    else:
                        st.info(f"Plate {best_text} was already in the CSV.")

            # Display annotated frame and progress separately.
            annotated = result.plot()
            frame_view.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )

            if total_frames > 0:
                progress_bar.progress(min(frame_number / total_frames, 1.0))
                progress_view.info(f"Processing frame {frame_number} / {total_frames}")
            else:
                progress_view.info(f"Processing frame {frame_number}")

        progress_bar.progress(1.0)
        st.success("Video processing finished.")

    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# -------------------- STREAMLIT PAGE --------------------
st.subheader("Live No-Helmet Violations")
violation_table = st.empty()
refresh_violation_table(violation_table)

uploaded_file = st.file_uploader(
    "Choose an image or video",
    type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    if uploaded_file.type.startswith("image/"):
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Detect Image"):
            with st.spinner("Detecting helmet violation and reading plate..."):
                detect_image(image, uploaded_file.name, violation_table)

    elif uploaded_file.type.startswith("video/"):
        st.video(uploaded_file)

        if st.button("Detect Video"):
            with st.spinner("Processing video. This can take some time..."):
                detect_video(uploaded_file.getvalue(), uploaded_file.name, violation_table)
