import pickle
import tempfile
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO

st.title("Parking Lot Slot Detection")

# Load the model from parking_model.pkl
@st.cache_resource
def load_model():
    pkl_path = r"C:\Users\nikhi\OneDrive\Innomatics\DEEP LEARNING\Convolutional Neural Network\class\projects\yolo\parking_model.pkl"
    with open(pkl_path, "rb") as f:
        ckpt = pickle.load(f)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        torch.save(ckpt, tmp.name)
        return YOLO(tmp.name)

model = load_model()

conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)

def sort_slots(detections):
    """Sorts slots row-by-row (top to bottom, left to right) so slot numbers stay ordered."""
    if not detections:
        return []

    detections.sort(key=lambda d: d["cy"])
    avg_h = np.mean([d["y2"] - d["y1"] for d in detections])
    row_threshold = avg_h * 0.5

    rows = []
    current_row = [detections[0]]

    for det in detections[1:]:
        if abs(det["cy"] - np.mean([r["cy"] for r in current_row])) <= row_threshold:
            current_row.append(det)
        else:
            rows.append(current_row)
            current_row = [det]
    rows.append(current_row)

    ordered = []
    for row in rows:
        row.sort(key=lambda d: d["cx"])
        ordered.extend(row)

    return ordered

uploaded_file = st.file_uploader("Upload a parking lot image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)

    results = model.predict(img_np, conf=conf_threshold)
    boxes = results[0].boxes

    detections = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0].item())  # 0: car (occupied), 1: free
        detections.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "cx": (x1 + x2) / 2,
            "cy": (y1 + y2) / 2,
            "cls": cls_id
        })

    ordered_slots = sort_slots(detections)

    annotated_img = img_np.copy()
    free_slots = []
    occupied_slots = []

    # Assign a number (1 to N) to every slot and draw it
    for slot_num, slot in enumerate(ordered_slots, start=1):
        x1, y1, x2, y2 = slot["x1"], slot["y1"], slot["x2"], slot["y2"]

        if slot["cls"] == 1:
            free_slots.append(slot_num)
            color = (0, 200, 0)  # Green for free
            text = f"#{slot_num} Free"
        else:
            occupied_slots.append(slot_num)
            color = (255, 0, 0)  # Red for occupied
            text = f"#{slot_num} Occupied"

        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated_img,
            text,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Display counts and slot numbers using basic Streamlit widgets
    st.write("**Total Slots Detected:**", len(ordered_slots))
    st.write("**Occupied Slots Count:**", len(occupied_slots))
    st.write("**Free Slots Count:**", len(free_slots))

    if free_slots:
        st.success(f"Free Slot Numbers: {free_slots}")
    else:
        st.error("No free slots available.")

    st.write(f"Occupied Slot Numbers: {occupied_slots}")

    st.image(annotated_img, caption="Detected Parking Slots", use_container_width=True)