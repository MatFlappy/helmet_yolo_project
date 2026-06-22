import os
from datetime import datetime

import pandas as pd
import streamlit as st
from ultralytics import YOLO
from PIL import Image


MODEL_PATH = "runs/detect/train-3/weights/best.pt"
HISTORY_FILE = "yolo_history.xlsx"

model = YOLO(MODEL_PATH)

st.title("Контроль касок на строительной площадке")

uploaded_file = st.file_uploader(
    "Загрузите снимок с дрона",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Исходное изображение")
    st.image(image)

    results = model(image, conf=0.25)
    result_img = results[0].plot()

    st.subheader("Результат детекции")
    st.image(result_img)

    counts = {
        "Person": 0,
        "Hardhat": 0,
        "NO-Hardhat": 0,
        "Safety Vest": 0,
        "NO-Safety Vest": 0,
        "machinery": 0,
        "vehicle": 0
    }

    detections = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[cls_id]

        if class_name in counts:
            counts[class_name] += 1

        detections.append({
            "class": class_name,
            "confidence": round(conf, 3)
        })

    st.subheader("Статистика")
    st.write(f"Людей найдено: {counts['Person']}")
    st.write(f"Касок найдено: {counts['Hardhat']}")
    st.write(f"Без каски: {counts['NO-Hardhat']}")
    st.write(f"Жилетов найдено: {counts['Safety Vest']}")
    st.write(f"Без жилета: {counts['NO-Safety Vest']}")
    st.write(f"Техники найдено: {counts['machinery']}")
    st.write(f"Транспорта найдено: {counts['vehicle']}")

    if counts["NO-Hardhat"] > 0:
        st.error("Обнаружены работники без каски")
    else:
        st.success("Нарушений по каскам не обнаружено")

    record = {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": uploaded_file.name,
        "persons": counts["Person"],
        "hardhat": counts["Hardhat"],
        "no_hardhat": counts["NO-Hardhat"],
        "safety_vest": counts["Safety Vest"],
        "no_safety_vest": counts["NO-Safety Vest"],
        "machinery": counts["machinery"],
        "vehicle": counts["vehicle"]
    }

    if os.path.exists(HISTORY_FILE):
        df = pd.read_excel(HISTORY_FILE)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])

    df.to_excel(HISTORY_FILE, index=False)

    st.subheader("История проверок")
    st.dataframe(df)

    with open(HISTORY_FILE, "rb") as f:
        st.download_button(
            "Скачать Excel-отчёт",
            f,
            file_name="helmet_yolo_report.xlsx"
        )