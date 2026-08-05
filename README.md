# 🌱 Agricora AI: Explainable RAG System for Crop Disease Detection

Agricora AI is an advanced, end-to-end Machine Learning web application designed to diagnose crop diseases from leaf images with unparalleled accuracy and transparency. 

What sets Agricora AI apart from traditional prediction models is its dual-engine architecture:
1. **Explainable AI (XAI)**: Uses Grad-CAM to visually explain the CNN's predictions by generating heatmaps over the infected regions of the leaf.
2. **Retrieval-Augmented Generation (RAG)**: Integrates a highly accurate, domain-specific Agricultural Knowledge Engine (AKE) built on ChromaDB. When a disease is detected, the system retrieves peer-reviewed PDF documents (from UC IPM, Cornell, Penn State, etc.), re-ranks them using cross-encoders, and uses a Large Language Model to synthesize authoritative, localized treatment protocols.

## ✨ Key Features

- **High-Accuracy CNN Diagnosis**: Powered by a custom-trained Convolutional Neural Network capable of identifying dozens of distinct crop-disease pairs.
- **Visual Transparency (Grad-CAM)**: Generates real-time heatmaps indicating exactly *where* the model detected the disease symptoms on the uploaded leaf, building trust with farmers and agricultural experts.
- **Authentic Knowledge Retrieval (RAG)**: Automatically searches an embedded vector database of authentic agricultural extension PDFs to find exact treatments for the diagnosed crop and disease.
- **Cross-Encoder Re-Ranking**: Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` to intelligently re-rank the retrieved PDF chunks, ensuring only the most relevant paragraphs are passed to the LLM.
- **LLM Consensus Engine**: Synthesizes the retrieved chunks into actionable Organic, Chemical, and Integrated Pest Management (IPM) strategies, fully backed by citations.
- **Analytics Dashboard**: A real-time data visualization dashboard tracking diagnosis history, crop health ratios, and frequent diseases.
- **Export to PDF**: Instantly generate and download beautifully formatted medical-style reports for the diagnosed crop.

## 🏗️ System Architecture

1. **Frontend**: HTML5, Vanilla CSS, Bootstrap 5, Chart.js.
2. **Backend**: Python, Flask, SQLite3 for historical data tracking.
3. **Computer Vision**: TensorFlow / Keras for the CNN, OpenCV for Grad-CAM overlay processing.
4. **Knowledge Engine (RAG)**: 
   - **Vector Store**: ChromaDB
   - **Embeddings**: `all-MiniLM-L6-v2`
   - **Re-Ranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
   - **LLM**: Gemini-1.5-Pro (via Google Generative AI)

## 📸 Application Screenshots

*(Paste your UI screenshots here - e.g., Homepage, Diagnosis Result, Dashboard)*

## 📊 Model Performance

*(Paste your Confusion Matrix here)*

*(Paste your Training and Validation Curves here)*

## 🚀 Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/im-avaneesh/agricora-explainable-rag-ai.git
   cd agricora-explainable-rag-ai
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

4. **Environment Configuration**
   ```bash
   cp .env.example .env
   # Open .env and add your GEMINI_API_KEY for the LLM to function
   ```

5. **Start the server**
   ```bash
   python app.py
   ```
   The application will be running locally at `http://127.0.0.1:5000/`.
