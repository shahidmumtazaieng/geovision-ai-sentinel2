GeoVision AI is a production-ready geospatial deep learning platform designed to classify Sentinel-2 satellite imagery into 10 distinct land cover classes. It showcases an end-to-end Earth Observation (EO) pipeline combining deep transfer learning (via MobileNetV2) and interactive web visualization.

---

## 🛰️ Project Objectives & Highlights
* **Transfer Learning on Remote Sensing**: Optimizes a MobileNetV2 architecture on RGB bands of the EuroSAT dataset to map distinct geographical footprints.
* **10 Land Cover Classes**: Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, Pasture, Permanent Crop, Residential, River, and Sea/Lake.
* **Interactive GIS UI**: An integrated Streamlit dashboard designed to showcase model metrics, explore Sentinel-2 class demographics, and perform drag-and-drop raster patch classification.

<img width="1418" height="552" alt="image" src="https://github.com/user-attachments/assets/c5d2c937-586b-41e9-95d2-f8ea1e136a1f" />
markdown_content = """# 🌍 GeoVision AI: Sentinel-2 Satellite Image Classification & Land Cover Intelligence Platform




---

## 🛠️ Repository Structure
```text
├── app.py                     # Streamlit web application & visualization dashboard
├── geovision_mobilenetv2.keras # Saved optimized TensorFlow model weights
├── class_indices.json         # Mapping of class index outputs to land cover labels
├── training_curves.png        # Training accuracy & validation loss curve visualization
├── requirements.txt           # Python application dependencies
└── README.md                  # Academic-grade documentation (this file)
```

---

## 🚀 Getting Started & Execution

### 1. Installation
Ensure you have Python 3.8+ installed, then clone this repository and install the production dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Dashboard
Launch the local Streamlit server to visualize land-cover taxonomy maps and run live classification predictions:
```bash
streamlit run app.py
```

---

## 📊 Model Performance Metrics
* The underlying model adapts pre-trained **ImageNet feature extractors** coupled with customized fully connected layers, dropout regularization ($0.3$), and a final Softmax classifier.
* Model evaluation charts, accuracy histories, and loss curves can be reviewed directly in the **Model Performance Metrics** section of the Streamlit application interface.
"""

# Save the README.md file
with open('README.md', 'w', encoding='utf-8') as f:
    f.write(markdown_content.strip())

print("✔ README.md successfully updated and written to the workspace!")
