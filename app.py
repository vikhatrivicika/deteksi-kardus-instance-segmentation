import os
import streamlit as st
import torch
import cv2
import numpy as np
import time
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
from build_mobilenetv3 import build_mobilenetv3_small_fpn_backbone

os.environ["STREAMLIT_DISABLE_WATCHDOG_WARN"] = "1"

# ============ Fungsi Hitung Waktu Deteksi Tunggal ============
def measure_detection_time(predictor, image):
    start = time.time()
    output = predictor(image)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.time()
    detection_time = round((end - start) * 1000, 2)  # ms
    return output, detection_time

# ============ Resize untuk tampilan UI saja ============
def resize_for_display(image_rgb, max_width=600):
    h, w = image_rgb.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image_rgb, (new_w, new_h))
    return image_rgb

# ============ Load Models (Optimized) ============
@st.cache_resource
def load_models():
    from detectron2 import model_zoo

    # Default Model (ResNet50)
    cfg_default = get_cfg()
    cfg_default.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg_default.MODEL.WEIGHTS = "models/default_model.pth"
    cfg_default.MODEL.ROI_HEADS.NUM_CLASSES = 4
    cfg_default.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    cfg_default.MODEL.DEVICE = "cpu"
    cfg_default.DATASETS.TEST = ("my_dataset_val",)
    predictor_default = DefaultPredictor(cfg_default)

    # Custom Model (MobileNetV3 Small)
    cfg_custom = get_cfg()
    cfg_custom.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg_custom.MODEL.BACKBONE.NAME = "build_mobilenetv3_small_fpn_backbone"
    cfg_custom.MODEL.FPN.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    cfg_custom.MODEL.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    cfg_custom.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    cfg_custom.MODEL.WEIGHTS = "models/custom_model.pth"
    cfg_custom.MODEL.ROI_HEADS.NUM_CLASSES = 4
    cfg_custom.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    cfg_custom.MODEL.DEVICE = "cpu"
    cfg_custom.DATASETS.TEST = ("my_dataset_val",)
    cfg_custom.MODEL.FPN.SQUARE_PAD = 0
    predictor_custom = DefaultPredictor(cfg_custom)

    return predictor_default, predictor_custom

# ================== STREAMLIT ==================
st.set_page_config(layout="wide")
st.title("📦 Deteksi Kardus - Optimized CPU Mode")

# Load model
predictor_default, predictor_custom = load_models()
MetadataCatalog.get("my_dataset_val").thing_classes = ["Sky", "Fatqua", "Levios", "Elvios"]

uploaded_file = st.file_uploader("Upload gambar (.jpg/.png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    filename = uploaded_file.name
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Tampilkan preview gambar upload dengan ukuran terbatas
    st.markdown(f"**🖼️ Gambar: {filename}**")
    preview = resize_for_display(image_rgb, max_width=500)
    col_prev, col_empty = st.columns([1, 1])
    with col_prev:
        st.image(preview, caption="Preview gambar upload", use_container_width=True)

    if st.button("🔍 Deteksi Sekarang"):
        with st.spinner("Sedang memproses..."):

            # Inference masing-masing
            output_custom, time_custom = measure_detection_time(predictor_custom, image)
            output_default, time_default = measure_detection_time(predictor_default, image)

            n_custom = len(output_custom["instances"])
            n_default = len(output_default["instances"])

            if n_custom == 0 and n_default == 0:
                st.warning("⚠️ Tidak ada objek terdeteksi.")
            else:
                st.markdown("---")
                st.markdown("### 🔬 Hasil Deteksi")
                col1, col2 = st.columns(2)

                with col1:
                    if n_custom > 0:
                        vis_custom = Visualizer(image_rgb[:, :, ::-1], MetadataCatalog.get("my_dataset_val"), scale=1.0)
                        img_custom = vis_custom.draw_instance_predictions(output_custom["instances"].to("cpu")).get_image()[:, :, ::-1]
                        img_custom_display = resize_for_display(img_custom, max_width=600)
                        st.markdown(f"**[Custom - MobileNetV3]**  \n🕒 Waktu: `{time_custom} ms` | 📦 Objek: `{n_custom}`")
                        st.image(img_custom_display, use_container_width=True)
                    else:
                        st.error("❌ Model Custom tidak mendeteksi objek.")

                with col2:
                    if n_default > 0:
                        vis_default = Visualizer(image_rgb[:, :, ::-1], MetadataCatalog.get("my_dataset_val"), scale=1.0)
                        img_default = vis_default.draw_instance_predictions(output_default["instances"].to("cpu")).get_image()[:, :, ::-1]
                        img_default_display = resize_for_display(img_default, max_width=600)
                        st.markdown(f"**[Default - ResNet50]**  \n🕒 Waktu: `{time_default} ms` | 📦 Objek: `{n_default}`")
                        st.image(img_default_display, use_container_width=True)
                    else:
                        st.error("❌ Model Default tidak mendeteksi objek.")
