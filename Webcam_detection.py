import streamlit as st
import cv2
import numpy as np
from PIL import Image

def run_Webcam_detection(model):
    st.title("📸 Webcam Object Detection")

    run = st.checkbox("Start Webcam")
    FRAME_WINDOW = st.image([])

    if run:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Could not open webcam.")
            return

        # Streamlit doesn't support infinite loops well—use `st.button` or `st.checkbox` with `while True` cautiously
        while True:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Failed to grab frame from webcam.")
                break

            frame_resized = cv2.resize(frame, (640, 640))
            results = model.predict(frame_resized, verbose=False)
            annotated_frame = results[0].plot()
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            FRAME_WINDOW.image(annotated_frame)

            # Add a small delay to avoid freezing
            if st.button("Stop"):
                break

        cap.release()
    else:
        st.info("☝️ Check the box to start webcam detection.")