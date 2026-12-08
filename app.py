import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os

st.set_page_config(page_title="GeoVision AI - Sentinel-2 Land Cover Platform", layout="wide")

st.title("🌍 GeoVision AI")
st.subheader("Sentinel-2 Satellite Image Classification & Land Cover Intelligence Platform")

# Sidebar Navigation
page = st.sidebar.selectbox("Navigate", ["Project Overview", "Exploratory Analysis", "Satellite Image Predictor", "Model Performance Metrics", "Application Guide"])

# Load metadata mapping
class_names = []
if os.path.exists('class_indices.json'):
    with open('class_indices.json', 'r') as f:
        indices = json.load(f)
        class_names = [indices[str(i)] for i in range(len(indices))]
else:
    class_names = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']

if page == "Project Overview":
    st.markdown("""
### 🛰️ Erasmus Mundus Copernicus Master (CDE) Portfolio Project
Welcome to **GeoVision AI**, a production-ready Earth Observation platform designed to demonstrate state-of-the-art Deep Learning classification workflows on Sentinel-2 satellite imagery.

#### 🔬 Core Features:
* **Deep Transfer Learning**: Utilizes MobileNetV2 optimized classifier heads.
* **Real-time Diagnostic Intelligence**: Instant remote sensing patch inference.
* **Multi-class Land Cover Mapping**: Maps inputs to 10 unique classes including Forest, Sea/Lake, Industrial, and more.
""")
    if os.path.exists('/content/eurosat-overview.png'):
        st.image('/content/eurosat-overview.png', caption="EuroSAT Sentinel-2 RGB Overview Map Grid")

elif page == "Exploratory Analysis":
    st.markdown("### 📊 Dataset Exploration & Class Demographics")
    st.write(f"Found {len(class_names)} distinct geographical classes of EuroSAT.")
    st.json(class_names)

elif page == "Satellite Image Predictor":
    st.markdown("### 🔮 Sentinel-2 Land Cover Predictor")
    uploaded_file = st.file_uploader("Upload a Sentinel-2 Image Patch (.jpg / .png)...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Sentinel Patch", use_container_width=True)

        # Prepare and predict
        if os.path.exists('geovision_mobilenetv2.keras'):
            with col2:
                st.write("🔮 Analyzing Geospatial Signatures...")
                img_resized = image.resize((224, 224))
                img_array = np.array(img_resized) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                model = tf.keras.models.load_model('geovision_mobilenetv2.keras')
                preds = model.predict(img_array)[0]
                best_class_idx = np.argmax(preds)
                confidence = preds[best_class_idx]

                st.success(f"**Classification Result: {class_names[best_class_idx]}**")
                st.metric("Prediction Confidence", f"{confidence * 100:.2f}%")

                # Progress bar charts
                for idx, c_name in enumerate(class_names):
                    st.progress(float(preds[idx]), text=f"{c_name}: {preds[idx]*100:.1f}%")
        else:
            st.error("Serialized model file 'geovision_mobilenetv2.keras' not found in workspace.")

elif page == "Model Performance Metrics":
    st.markdown("### 📈 Deep Learning Training Metrics")
    if os.path.exists('training_curves.png'):
        st.image('training_curves.png', caption="MobileNetV2 Optimization Charts")
    else:
        st.info("Execute model training to generate performance metrics visualizations.")

elif page == "Application Guide":
    st.markdown("""
### 🎓 Copernicus Master (CDE) Admission Cover
This project serves as a showcase of Geospatial Computer Vision expertise, fulfilling standard application portfolios for Digital Earth, remote sensing, and satellite sensor pipeline automation.
""")
