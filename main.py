import streamlit as st
from ultralytics import YOLO
from video_detection import run_video_detection
from Webcam_detection import run_Webcam_detection
from image_detection import run_image_detection

st.set_page_config(page_title="YOLO model by JIT students", layout="wide")
st.title("YOLO Detection App")

model_path = "yolov8n.pt"
model = YOLO(model_path)

option = st.sidebar.selectbox(
    "Select Mode",
    ["Evaluate Image","evaluate video","Evaluate Webcam"]
)

if option == "Evaluate Image":
    run_image_detection(model)
elif option =="evaluate video":
    run_video_detection(model)
elif option=="Evaluate Webcam":
    run_Webcam_detection(model)
