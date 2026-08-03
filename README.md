# 🌱 Crop Disease Detection using Explainable AI

An end-to-end Machine Learning web application that diagnoses crop diseases from leaf images and provides explainable results using Grad-CAM. Built with Flask, TensorFlow, and Bootstrap 5.

## ✨ Features

- **Accurate Diagnosis**: Uses a fine-tuned EfficientNetB0 model trained on 50,000+ images across 29 distinct crop-disease classes.
- **Explainable AI (Grad-CAM)**: Visualizes the regions of the leaf that the model focused on when making its prediction, building trust and transparency.
- **Comprehensive Disease Database**: Provides detailed information on symptoms, causes, organic treatments, chemical treatments, and prevention techniques.
- **Analytics Dashboard**: Real-time insights into prediction history, crop health ratios, and most frequently detected diseases.
- **PDF Report Generation**: Instantly export diagnosis results to a beautifully formatted PDF.
- **Dark Mode Support**: Seamless toggle between light and dark modes for better accessibility.

## 🛠️ Tech Stack

- **Backend**: Python, Flask, SQLite3
- **Machine Learning**: TensorFlow, Keras, OpenCV (for Grad-CAM)
- **Frontend**: HTML5, Vanilla CSS, Bootstrap 5, Chart.js, HTML2PDF.js
- **Hardware Acceleration**: Apple Metal API (`tensorflow-metal`) for M-series Mac GPUs.

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/crop-disease-detection.git
   cd crop-disease-detection
   ```

2. **Set up a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your specific configurations
   ```

5. **Run the application**
   ```bash
   python app.py
   ```
   The application will be available at `http://127.0.0.1:5000/`.

## 📁 Project Structure

```
crop-disease-detection/
├── app.py                      # Application entry point
├── config.py                   # Application configuration
├── requirements.txt            # Python dependencies
├── models/                     # ML models, history, and database
│   ├── trained_model.keras     # Trained EfficientNetB0 model
│   ├── class_indices.json      # Mapping from model output to disease names
│   ├── predictor.py            # Inference logic
│   └── gradcam.py              # Grad-CAM heatmap generation
├── routes/                     # Flask Blueprints for different app sections
│   ├── home.py                 # Landing page
│   ├── diagnose.py             # Image upload and prediction workflow
│   ├── dashboard.py            # Analytics dashboard
│   └── history.py              # Prediction history
├── services/                   # Business logic and external integrations
│   ├── prediction_service.py   # Singleton service for model inference
│   └── database_service.py     # SQLite database connection and initialization
├── static/                     # CSS, JS, and uploaded/generated images
├── templates/                  # Jinja2 HTML templates
└── data/                       # Static knowledge base
    └── disease_info.json       # Comprehensive database of treatments
```

## 📸 Screenshots

*(Add your screenshots here)*

## 📄 License

This project is licensed under the MIT License.
