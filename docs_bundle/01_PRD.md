# Product Requirements Document (PRD)

## Project

**Name:** Crop Disease Detection using Explainable AI

**Type:** Final Year Major Project

**Goal:** Build a Flask-based web application that detects crop diseases
from leaf images using a deep learning model and explains predictions
using Grad-CAM.

------------------------------------------------------------------------

# Objectives

-   Detect crop diseases from uploaded leaf images.
-   Display prediction confidence.
-   Show Top-3 predictions.
-   Generate Grad-CAM heatmap.
-   Display disease information.
-   Suggest treatments and prevention methods.
-   Store prediction history.
-   Show analytics dashboard.
-   Generate downloadable PDF reports.
-   Provide a clean and responsive web interface.

------------------------------------------------------------------------

# Technology Stack

## Backend

-   Python
-   Flask

## Frontend

-   HTML
-   CSS
-   Bootstrap 5
-   JavaScript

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

# Dataset

-   Dataset is provided by the project owner.
-   Do NOT download datasets automatically.
-   Dataset path must be configurable.
-   Class names must be discovered dynamically from the dataset
    directory.
-   Do NOT hardcode class names.
-   Current dataset contains 29 classes.

Example:

dataset/ └── train/ ├── Apple\_**Apple_Scab/ ├── Apple**\_Black_Rot/ ├──
... └── Tomato\_\_\_Healthy/

------------------------------------------------------------------------

# Core Features

## F-01 Home

-   Project introduction
-   Feature overview
-   Navigation

## F-02 Disease Detection

-   Upload leaf image
-   Preview uploaded image
-   Validate file type
-   Predict disease

## F-03 Prediction Result

Display:

-   Crop Name
-   Disease Name
-   Confidence Score
-   Top-3 Predictions
-   Inference Time

## F-04 Explainable AI

Generate:

-   Grad-CAM heatmap
-   Heatmap overlay
-   Explanation image

## F-05 Disease Details

Display:

-   Description
-   Symptoms
-   Causes
-   Severity
-   Organic Treatment
-   Chemical Treatment
-   Prevention

## F-06 Prediction History

Store every prediction.

Each record contains:

-   Timestamp
-   Crop
-   Disease
-   Confidence
-   Image
-   Heatmap

## F-07 Analytics Dashboard

Display:

-   Total Predictions
-   Healthy vs Diseased
-   Disease Distribution
-   Confidence Distribution
-   Recent Predictions

## F-08 PDF Report

Generate report containing:

-   Uploaded image
-   Heatmap
-   Prediction
-   Confidence
-   Disease details
-   Treatments
-   Date & Time

------------------------------------------------------------------------

# Pages

-   Home
-   Diagnose
-   Result
-   History
-   Dashboard
-   Disease Library
-   About

------------------------------------------------------------------------

# Non-Functional Requirements

-   Responsive UI
-   Modular codebase
-   Clean folder structure
-   Fast inference
-   Error handling
-   Easy maintenance
-   Scalable architecture

------------------------------------------------------------------------

# Out of Scope

Do NOT implement:

-   Login / Signup
-   Admin Panel
-   Chatbot
-   Weather API
-   IoT
-   Mobile App
-   Live Camera Detection
-   Blockchain
-   Cloud Storage

------------------------------------------------------------------------

# Expected Folder Structure

The project should follow a modular architecture.

Major modules:

-   Frontend
-   Backend
-   ML Model
-   Database
-   Reports
-   Static Assets
-   Templates
-   Configuration
-   Utilities

Detailed folder structure is defined in `02_Architecture.md`.

------------------------------------------------------------------------

# Success Criteria

The project is complete when:

-   Images can be uploaded.
-   Disease prediction works correctly.
-   Grad-CAM is generated.
-   Disease details are shown.
-   Prediction history is stored.
-   Dashboard displays analytics.
-   PDF report can be downloaded.
-   UI is responsive.
-   Code is modular and maintainable.

------------------------------------------------------------------------

# Priority

  Feature              Priority
  -------------------- ----------
  Disease Detection    High
  Grad-CAM             High
  Disease Details      High
  Prediction History   High
  Dashboard            Medium
  PDF Report           Medium
  Responsive UI        High

------------------------------------------------------------------------

End of PRD
