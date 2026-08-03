# System Architecture

## Overview

The application follows a modular architecture where each component has
a single responsibility.

``` text
User
    │
    ▼
Frontend (HTML + CSS + Bootstrap + JavaScript)
    │
    ▼
Flask Routes
    │
    ▼
Business Logic (Services)
    │
    ├──────────────┐
    ▼              ▼
AI Model       SQLite Database
    │              │
    ▼              ▼
Prediction     History Storage
    │
    ▼
Grad-CAM
    │
    ▼
Result Page
```

------------------------------------------------------------------------

# Tech Stack

## Frontend

-   HTML5
-   CSS3
-   Bootstrap 5
-   JavaScript

## Backend

-   Python
-   Flask

## Machine Learning

-   TensorFlow / Keras
-   EfficientNetB0
-   OpenCV
-   NumPy
-   Pandas

## Database

-   SQLite

## Visualization

-   Chart.js

## Reports

-   ReportLab

------------------------------------------------------------------------

# Project Structure

``` text
CropDiseaseDetection/
│
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── dataset/
├── models/
│   ├── trained_model.keras
│   ├── predictor.py
│   └── gradcam.py
├── routes/
│   ├── home.py
│   ├── diagnose.py
│   ├── dashboard.py
│   └── history.py
├── services/
│   ├── prediction_service.py
│   ├── report_service.py
│   └── database_service.py
├── database/
│   └── predictions.db
├── reports/
├── static/
│   ├── css/
│   ├── js/
│   ├── uploads/
│   └── heatmaps/
├── templates/
│   ├── home.html
│   ├── diagnose.html
│   ├── result.html
│   ├── dashboard.html
│   ├── history.html
│   └── about.html
└── docs/
```

------------------------------------------------------------------------

# Application Flow

``` text
Upload Image
    ↓
Validate Image
    ↓
Preprocess Image
    ↓
Model Prediction
    ↓
Top-3 Predictions
    ↓
Generate Grad-CAM
    ↓
Store Result
    ↓
Display Result
    ↓
Generate PDF (Optional)
```

------------------------------------------------------------------------

# Pages

## Home

-   Project introduction
-   Quick navigation

## Diagnose

-   Upload image
-   Preview image
-   Start prediction

## Result

-   Uploaded image
-   Prediction
-   Confidence
-   Top-3 predictions
-   Grad-CAM
-   Disease details
-   Treatments

## Dashboard

-   Total predictions
-   Disease distribution
-   Healthy vs Diseased
-   Confidence statistics

## History

-   Previous predictions
-   Search
-   View details

## About

-   Project information
-   Technologies used

------------------------------------------------------------------------

# Database

Table: `predictions`

Columns: - id - timestamp - crop - disease - confidence - image_path -
heatmap_path

------------------------------------------------------------------------

# Image Processing Pipeline

Validation → Resize → RGB → Normalize → Tensor → Prediction

------------------------------------------------------------------------

# Prediction Pipeline

Image → TensorFlow Model → Scores → Top-3 → Confidence

------------------------------------------------------------------------

# Grad-CAM Pipeline

Prediction → Gradients → Heatmap → Overlay → Save

------------------------------------------------------------------------

# PDF Report

Include: - Uploaded image - Heatmap - Prediction - Confidence - Disease
information - Treatments - Timestamp

------------------------------------------------------------------------

# Configuration

Store in `config.py`: - Dataset path - Model path - Upload folder -
Database path - Allowed file types - Maximum upload size

Do not hardcode paths.

------------------------------------------------------------------------

# Error Handling

Handle: - Invalid image - Unsupported format - Missing model -
Prediction failure - Database failure

Always show user-friendly messages.

------------------------------------------------------------------------

# Deployment

Primary: - Localhost

Optional: - Render - Railway - VPS

------------------------------------------------------------------------

End of Architecture
