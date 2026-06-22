import streamlit as st
from ultralytics import YOLO
import cv2
import time
import socket
import numpy as np
from PIL import Image
import io
from datetime import datetime

RTMP_URL = "rtmp://192.168.0.101:1935/live"

MODEL_PATH = "runs/detect/train-3/weights/best.pt"

@st.cache_resource
def load_model():
    model = YOLO(MODEL_PATH)
    return model

try:
    model = load_model()
except Exception as e:
    st.error(f"❌ Ошибка загрузки модели: {e}")
    st.stop()


st.markdown("""
<style>
    /* Анимация для статуса */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .status-safe {
        background: linear-gradient(90deg, #00c853, #69f0ae);
        padding: 15px;
        border-radius: 10px;
        color: white;
        font-weight: bold;
        text-align: center;
        animation: pulse 2s infinite;
    }
    
    .status-danger {
        background: linear-gradient(90deg, #d50000, #ff1744);
        padding: 15px;
        border-radius: 10px;
        color: white;
        font-weight: bold;
        text-align: center;
        animation: pulse 1s infinite;
    }
    
    .status-warning {
        background: linear-gradient(90deg, #ff6f00, #ffab00);
        padding: 15px;
        border-radius: 10px;
        color: white;
        font-weight: bold;
        text-align: center;
        animation: pulse 1.5s infinite;
    }
    
    .status-neutral {
        background: linear-gradient(90deg, #424242, #757575);
        padding: 15px;
        border-radius: 10px;
        color: white;
        font-weight: bold;
        text-align: center;
    }
    
    .metric-card {
        background: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    
    .big-number {
        font-size: 48px;
        font-weight: bold;
    }
    
    /* Кастомный скролл */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1a1a2e;
    }
    ::-webkit-scrollbar-thumb {
        background: #e94560;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #ff6b81;
    }
    
    /* Затемнение фона для видео */
    .stImage {
        border-radius: 10px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)


st.set_page_config(
    page_title="Контроль касок с дрона",
    layout="wide",
    initial_sidebar_state="expanded"
)

col_title1, col_title2 = st.columns([3, 1])
with col_title1:
    st.title("Контроль касок на стройплощадке")
    st.caption(f"Трансляция в реальном времени | {datetime.now().strftime('%H:%M:%S')}")
with col_title2:
    st.image("https://img.icons8.com/color/96/000000/drone.png", width=80)

st.divider()


with st.expander("Настройки", expanded=False):
    col_set1, col_set2, col_set3 = st.columns(3)
    
    with col_set1:
        rtmp_url = st.text_input("RTMP URL:", RTMP_URL)
        conf_threshold = st.slider("Порог уверенности:", 0.1, 0.9, 0.25, 0.05)
    
    with col_set2:
        skip_frames = st.slider("Пропускать кадров:", 1, 10, 3, 1)
        resize_factor = st.slider("Размер кадра:", 0.1, 0.5, 0.3, 0.05)
    
    with col_set3:
        st.write("**Информация о модели:**")
        st.write(f"- Классы: {len(model.names)}")
        st.write(f"- Путь: `{MODEL_PATH}`")


col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])

with col_btn1:
    connect = st.button("ПОДКЛЮЧИТЬСЯ", use_container_width=True, type="primary")

with col_btn2:
    if st.button("ОСТАНОВИТЬ", use_container_width=True):
        if 'cap' in st.session_state and st.session_state.cap:
            st.session_state.cap.release()
        st.session_state.running = False
        st.rerun()

with col_btn3:
    if st.button("СДЕЛАТЬ СНИМОК", use_container_width=True):
        if 'last_frame' in st.session_state and st.session_state.last_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"screenshot_{timestamp}.jpg", st.session_state.last_frame)
            st.success(f"✅ Снимок сохранен: screenshot_{timestamp}.jpg")



if 'running' not in st.session_state:
    st.session_state.running = False
    st.session_state.cap = None
    st.session_state.last_frame = None
    st.session_state.stats_history = []
    st.session_state.detections = []


status_placeholder = st.empty()

if connect:
    try:
        if st.session_state.cap:
            st.session_state.cap.release()
        
        status_placeholder.info("Подключение к стриму...")
        
        st.session_state.cap = cv2.VideoCapture(rtmp_url)
        st.session_state.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        time.sleep(1)
        
        if st.session_state.cap.isOpened():
            st.session_state.running = True
            status_placeholder.success("🟢 СТРИМ АКТИВЕН!")
        else:
            st.session_state.running = False
            status_placeholder.error("❌ Ошибка подключения!")
    except Exception as e:
        st.error(f"Ошибка: {e}")


if st.session_state.running and st.session_state.cap:
    
    # Основные колонки: Видео + Информация
    col_video, col_info = st.columns([2, 1])
    
    with col_video:
        video_placeholder = st.empty()
        
        # Индикатор загрузки
        status_bar = st.empty()
    
    with col_info:
        # Информационная панель
        info_placeholder = st.empty()
        stats_placeholder = st.empty()
        detections_placeholder = st.empty()
    
    # Цикл обработки
    frame_count = 0
    processed_count = 0
    no_frames = 0
    fps_counter = 0
    fps_time = time.time()
    current_fps = 0
    
    while st.session_state.running:
        try:
            # Пропускаем кадры
            for _ in range(skip_frames):
                ret, frame = st.session_state.cap.read()
                if not ret:
                    break
            
            if not ret:
                no_frames += 1
                if no_frames > 30:
                    status_bar.warning("Потеря сигнала...")
                    no_frames = 0
                time.sleep(0.1)
                continue
            
            no_frames = 0
            frame_count += 1
            
            # Сохраняем кадр для снимка
            st.session_state.last_frame = frame
            
            # Уменьшаем размер
            if resize_factor < 1.0:
                new_width = int(frame.shape[1] * resize_factor)
                new_height = int(frame.shape[0] * resize_factor)
                small_frame = cv2.resize(frame, (new_width, new_height))
            else:
                small_frame = frame
            
            # Обработка
            results = model(small_frame, conf=conf_threshold, verbose=False)
            annotated_frame = results[0].plot()
            
            # Анализ
            people = []
            helmets = []
            no_helmets = []
            all_detections = []
            
            for box in results[0].boxes:
                cls = int(box.cls[0])
                cls_name = model.names[cls]
                conf = float(box.conf[0])
                cls_lower = cls_name.lower()
                
                detection = f"{cls_name} ({conf:.2f})"
                all_detections.append(detection)
                
                if 'person' in cls_lower:
                    people.append(detection)
                elif 'helmet' in cls_lower or 'hardhat' in cls_lower:
                    if 'no-' in cls_lower or 'no_' in cls_lower:
                        no_helmets.append(detection)
                    else:
                        helmets.append(detection)
            
            # Сохраняем историю
            st.session_state.detections = all_detections
            
            # Подсчет FPS
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_time = time.time()
            
            # Определяем статус
            if no_helmets:
                status_type = "danger"
                status_text = "🚨 ОПАСНОСТЬ! Есть без касок!"
                status_class = "status-danger"
            elif helmets and not no_helmets:
                status_type = "safe"
                status_text = "✅ БЕЗОПАСНО! Все в касках"
                status_class = "status-safe"
            elif people:
                status_type = "warning"
                status_text = "⚠️ ВНИМАНИЕ! Люди без касок!"
                status_class = "status-warning"
            else:
                status_type = "neutral"
                status_text = "👤 Людей не обнаружено"
                status_class = "status-neutral"
            
            # Показываем видео (каждый 2-й кадр)
            if frame_count % 2 == 0:
                video_placeholder.image(annotated_frame, use_container_width=True)
            
            # ОБНОВЛЯЕМ ИНФОРМАЦИЮ
            if frame_count % 3 == 0:
                with info_placeholder.container():
                    # Статус
                    st.markdown(f'<div class="{status_class}">{status_text}</div>', unsafe_allow_html=True)
                    
                    # Метрики
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    with col_m1:
                        st.metric("👷 Людей", len(people), delta=None)
                    with col_m2:
                        st.metric("✅ В касках", len(helmets), delta=None)
                    with col_m3:
                        st.metric("❌ Без касок", len(no_helmets), delta=None)
                    with col_m4:
                        st.metric("⚡ FPS", current_fps)
                    
                    # Прогресс безопасности
                    if len(people) > 0:
                        safety_percent = (len(helmets) / len(people)) * 100
                        st.progress(safety_percent / 100)
                        st.caption(f"Безопасность: {safety_percent:.0f}%")
                    
                    # Детали
                    with st.expander("📋 Подробная информация", expanded=False):
                        if people:
                            st.write("**👤 Люди:**")
                            for p in people[:10]:
                                st.write(f"- {p}")
                        if helmets:
                            st.write("**✅ В касках:**")
                            for h in helmets[:10]:
                                st.write(f"- {h}")
                        if no_helmets:
                            st.write("**❌ Без касок:**")
                            for n in no_helmets[:10]:
                                st.write(f"- {n}")
                        if not all_detections:
                            st.write("Объектов не обнаружено")
            
            # СТАТИСТИКА
            if frame_count % 10 == 0:
                processed_count += 1
                stats_placeholder.caption(f"Кадров: {frame_count} | Обработано: {processed_count} | FPS: {current_fps}")
            
            time.sleep(0.03)
            
        except Exception as e:
            st.error(f"Ошибка: {e}")
            time.sleep(1)

with st.sidebar:
    st.header("Управление")
    
    # Статус подключения
    if st.session_state.running:
        st.success("🟢 Стрим активен")
        st.write(f"Кадров: {frame_count if 'frame_count' in locals() else 0}")
    else:
        st.info("⚪ Стрим не активен")
    
    st.divider()
    
    # Информация о трансляции
    st.header("📡 Трансляция")
    st.code(rtmp_url, language="text")
    
    st.divider()
    
    # Статистика сессии
    st.header("Статистика")
    if 'detections' in st.session_state:
        st.write(f"**Объектов обнаружено:** {len(st.session_state.detections)}")
        
        # Счетчики
        helmet_count = sum(1 for d in st.session_state.detections if 'helmet' in d.lower() and 'no-' not in d.lower())
        no_helmet_count = sum(1 for d in st.session_state.detections if 'no-' in d.lower() and 'helmet' in d.lower())
        person_count = sum(1 for d in st.session_state.detections if 'person' in d.lower())
        
        st.write(f"- 👷 Людей: {person_count}")
        st.write(f"- ✅ В касках: {helmet_count}")
        st.write(f"- ❌ Без касок: {no_helmet_count}")
    
    st.divider()
    
    # Информация о модели
    st.header("Модель")
    st.write(f"**Классы:** {len(model.names)}")
    st.write(f"**Путь:** `{MODEL_PATH}`")
    
    st.divider()
    st.caption("DJI Mini 2 - Контроль касок | v2.0")


st.divider()
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    st.caption(f"Обновлено: {datetime.now().strftime('%H:%M:%S')}")
with col_f2:
    st.caption("Контроль касок на стройплощадке")
with col_f3:
    st.caption("Нажмите 'СДЕЛАТЬ СНИМОК' для сохранения")