import tempfile
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import os
import numpy as np
import base64
import shutil
from datetime import datetime

# =========================
# Очистка временных файлов при запуске
# =========================

def cleanup_temp_files():
    """Очищает временные файлы"""
    temp_dir = tempfile.gettempdir()
    for item in os.listdir(temp_dir):
        if item.startswith('tmp') and (item.endswith('.mp4') or item.endswith('.avi') or item.endswith('.jpg')):
            try:
                os.remove(os.path.join(temp_dir, item))
            except:
                pass

cleanup_temp_files()

# =========================
# Загрузка модели YOLO
# =========================

MODEL_PATH = "runs/detect/train-3/weights/best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# =========================
# Интерфейс
# =========================

st.set_page_config(page_title="Контроль касок", layout="wide")

st.title("🚧 Контроль наличия касок на строительной площадке")

uploaded_file = st.file_uploader(
    "Загрузите изображение или видео",
    type=["jpg", "jpeg", "png", "mp4", "avi"]
)

if uploaded_file:
    ext = uploaded_file.name.split(".")[-1].lower()

    if ext in ["jpg", "jpeg", "png"]:
        # Обработка изображения
        image = Image.open(uploaded_file)
        
        st.subheader("📷 Исходное изображение")
        st.image(image)

        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            image.save(tmp.name)
            tmp_path = tmp.name
        
        try:
            results = model.predict(
                source=tmp_path, 
                conf=0.25,
                save=False
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        result_img = results[0].plot()
        
        st.subheader("🔍 Результат детекции")
        st.image(result_img)

        st.subheader("📋 Обнаружено:")
        has_helmet = False
        has_no_helmet = False
        
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names[cls]
            st.write(f"- {cls_name} — {conf:.2f}")
            
            cls_lower = cls_name.lower()
            if 'helmet' in cls_lower or 'hardhat' in cls_lower or 'hat' in cls_lower:
                if 'no-' not in cls_lower and 'no_' not in cls_lower:
                    has_helmet = True
            if 'no-helmet' in cls_lower or 'no_hardhat' in cls_lower or 'no-hardhat' in cls_lower:
                has_no_helmet = True
        
        if has_no_helmet:
            st.error("❌ ЕСТЬ ЛЮДИ БЕЗ КАСОК!")
        elif has_helmet:
            st.success("✅ Все в касках!")
        else:
            st.warning("⚠️ Люди не обнаружены")

    elif ext in ["mp4", "avi"]:
        # =============================================
        # Обработка видео
        # =============================================
        st.subheader("📹 Исходное видео")
        st.video(uploaded_file)

        st.info("⏳ Обработка видео... Пожалуйста, подождите.")

        # Сохраняем загруженное видео
        video_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(uploaded_file.read())
                video_path = tmp.name

            # Открываем видео
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                st.error("❌ Не удалось открыть видео")
                st.stop()
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # =============================================
            # АНАЛИЗ ВИДЕО
            # =============================================
            
            safe_frames = []
            unsafe_frames = []
            all_frames_with_people = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frame_count = 0
            max_frames_to_analyze = min(30, total_frames)
            sample_rate = max(1, total_frames // max_frames_to_analyze)
            
            while cap.isOpened() and len(all_frames_with_people) < max_frames_to_analyze:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % sample_rate == 0:
                    results = model(frame, conf=0.25)
                    
                    has_person = False
                    has_helmet = False
                    has_no_helmet = False
                    person_count = 0
                    helmet_count = 0
                    no_helmet_count = 0
                    frame_classes = []
                    
                    for box in results[0].boxes:
                        cls = int(box.cls[0])
                        cls_name = model.names[cls]
                        conf = float(box.conf[0])
                        cls_lower = cls_name.lower()
                        
                        frame_classes.append(f"{cls_name}({conf:.2f})")
                        
                        if 'person' in cls_lower or cls_name == 'Person':
                            has_person = True
                            person_count += 1
                        
                        if 'helmet' in cls_lower or 'hardhat' in cls_lower or 'hat' in cls_lower:
                            if 'no-' in cls_lower or 'no_' in cls_lower or 'not' in cls_lower:
                                has_no_helmet = True
                                no_helmet_count += 1
                            else:
                                has_helmet = True
                                helmet_count += 1
                    
                    if has_person:
                        if has_no_helmet:
                            frame_status = 'unsafe'
                        elif has_helmet and not has_no_helmet:
                            frame_status = 'safe'
                        else:
                            frame_status = 'unsafe'
                            no_helmet_count = person_count
                            has_no_helmet = True
                        
                        annotated_frame = results[0].plot()
                        
                        status_text_overlay = "⚠️ БЕЗ КАСКИ!" if frame_status == 'unsafe' else "✅ В КАСКЕ"
                        color = (0, 0, 255) if frame_status == 'unsafe' else (0, 255, 0)
                        
                        cv2.putText(annotated_frame, status_text_overlay, (10, 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                        cv2.putText(annotated_frame, f"Людей: {person_count}", (10, 60), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        frame_info = {
                            'frame': annotated_frame,
                            'number': frame_count,
                            'status': frame_status,
                            'person_count': person_count,
                            'helmet_count': helmet_count,
                            'no_helmet_count': no_helmet_count,
                            'classes': frame_classes
                        }
                        
                        all_frames_with_people.append(frame_info)
                        
                        if frame_status == 'unsafe':
                            unsafe_frames.append(frame_info)
                        else:
                            safe_frames.append(frame_info)
                
                frame_count += 1
                
                if frame_count % 30 == 0:
                    progress = min(1.0, frame_count / total_frames)
                    progress_bar.progress(progress)
                    status_text.text(f"Анализ видео: {frame_count}/{total_frames} кадров")
            
            cap.release()
            progress_bar.empty()
            status_text.empty()
            
            st.success("✅ Видео проанализировано!")
            
            # =============================================
            # ОТОБРАЖАЕМ РЕЗУЛЬТАТЫ
            # =============================================
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("👷 Кадров с людьми", len(all_frames_with_people))
            with col2:
                if len(all_frames_with_people) > 0:
                    safe_percent = (len(safe_frames) / len(all_frames_with_people)) * 100
                    st.metric("✅ В касках", f"{len(safe_frames)} ({safe_percent:.0f}%)")
                else:
                    st.metric("✅ В касках", len(safe_frames))
            with col3:
                if len(all_frames_with_people) > 0:
                    unsafe_percent = (len(unsafe_frames) / len(all_frames_with_people)) * 100
                    st.metric("❌ Без касок", f"{len(unsafe_frames)} ({unsafe_percent:.0f}%)")
                else:
                    st.metric("❌ Без касок", len(unsafe_frames))
            
            # =============================================
            # ПОКАЗЫВАЕМ КАДРЫ БЕЗ КАСОК
            # =============================================
            if unsafe_frames:
                st.subheader("🚨 Опасные моменты (без касок)")
                st.error(f"Найдено {len(unsafe_frames)} кадров без касок!")
                
                cols = st.columns(min(len(unsafe_frames), 3))
                for idx, (col, frame_info) in enumerate(zip(cols, unsafe_frames[:3])):
                    with col:
                        st.image(frame_info['frame'], caption=f"Кадр {frame_info['number']}")
                        st.error(f"❌ {frame_info['no_helmet_count']} человек без каски")
            
            # =============================================
            # ПОКАЗЫВАЕМ КАДРЫ В КАСКАХ
            # =============================================
            if safe_frames:
                st.subheader("✅ Безопасные моменты (все в касках)")
                st.success(f"Найдено {len(safe_frames)} кадров где все в касках!")
                
                cols = st.columns(min(len(safe_frames), 3))
                for idx, (col, frame_info) in enumerate(zip(cols, safe_frames[:3])):
                    with col:
                        st.image(frame_info['frame'], caption=f"Кадр {frame_info['number']}")
                        st.success(f"✅ Все {frame_info['person_count']} человек в касках")
            
            # =============================================
            # СОЗДАЕМ ВИДЕО С РАЗМЕТКОЙ (ИСПРАВЛЕНО)
            # =============================================
            st.subheader("🎬 Полное видео с разметкой")
            
            # Создаем видео
            output_path = tempfile.mktemp(suffix=".mp4")
            
            # ИСПРАВЛЕНО: Правильно открываем видео
            cap = cv2.VideoCapture(str(video_path))  # Явно преобразуем в строку
            
            if not cap.isOpened():
                st.error("❌ Не удалось открыть видео для создания результата")
                st.stop()
            
            # Уменьшаем разрешение для экономии места
            scale = 0.5
            new_width = int(width * scale)
            new_height = int(height * scale)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (new_width, new_height))
            
            progress_bar2 = st.progress(0)
            status_text2 = st.empty()
            
            frame_count = 0
            process_rate = 2  # Каждый 2-й кадр
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % process_rate == 0:
                    frame_small = cv2.resize(frame, (new_width, new_height))
                    results = model(frame_small, conf=0.25)
                    annotated_frame = results[0].plot()
                    out.write(cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR))
                
                frame_count += 1
                if frame_count % 30 == 0:
                    progress_bar2.progress(min(1.0, frame_count / total_frames))
                    status_text2.text(f"Создание видео: {frame_count}/{total_frames} кадров")
            
            cap.release()
            out.release()
            progress_bar2.empty()
            status_text2.empty()
            
            # Отображаем видео
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                with open(output_path, 'rb') as f:
                    video_bytes = f.read()
                    video_base64 = base64.b64encode(video_bytes).decode()
                    
                    video_html = f'''
                        <video width="100%" controls>
                            <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
                            Ваш браузер не поддерживает видео.
                        </video>
                    '''
                    st.markdown(video_html, unsafe_allow_html=True)
                
                with open(output_path, 'rb') as f:
                    st.download_button(
                        label="📥 Скачать видео с разметкой",
                        data=f,
                        file_name=f"result_{uploaded_file.name}",
                        mime="video/mp4"
                    )
                
                # Удаляем временный файл
                try:
                    os.remove(output_path)
                except:
                    pass
            else:
                st.warning("⚠️ Не удалось создать видео")
            
            # =============================================
            # ИТОГОВОЕ ЗАКЛЮЧЕНИЕ
            # =============================================
            if unsafe_frames:
                st.error(f"""
                ⚠️ **ВНИМАНИЕ!** 
                
                Обнаружено **{len(unsafe_frames)}** моментов, где люди находятся без касок!
                """)
            elif safe_frames:
                st.success("""
                ✅ **ОТЛИЧНО!** 
                
                Нарушений не обнаружено. Все работники в касках.
                """)
            else:
                st.info("ℹ️ В видео не обнаружено людей")
            
        except Exception as e:
            st.error(f"❌ Ошибка: {str(e)}")
        finally:
            # Очистка
            if video_path and os.path.exists(video_path):
                try:
                    os.remove(video_path)
                except:
                    pass
            cleanup_temp_files()

# =============================================
# Очистка при завершении
# =============================================

def on_close():
    cleanup_temp_files()

import atexit
atexit.register(on_close)