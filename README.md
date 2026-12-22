# 🎬 Netflix Recommendation & User Segmentation System

A content-based movie recommendation engine and interactive web application built on the **TMDB 5000** dataset, featuring exploratory **K-Means clustering**, **3D PCA segmentation**, and a Netflix-inspired **Streamlit** dashboard with **SQLite** authentication.

---

## ✨ Key Features

- **Content-Based Recommendation Engine:** Cleans and merges movie metadata into combined tags, vectorizes them using `CountVectorizer` (**5,000 features**), and ranks top similar titles via **Cosine Similarity**.
- **Exploratory Segmentation:** Applies **K-Means Clustering** and **Principal Component Analysis (PCA)** in a Jupyter notebook for visualizing movie groupings and clusters.
- **Fast Inference with Joblib:** Serializes pre-computed similarity artifacts (`similarity.joblib`) to avoid retraining on every run and serve instant recommendations.
- **Interactive Dashboard:** Netflix-themed **Streamlit** UI with movie poster fetching via the **OMDb API**.
- **User Authentication:** Lightweight, local **SQLite** database layer (`users.db`) for user sign-up and login.

---

## 🛠️ Tech Stack

- **Language:** Python
- **Machine Learning & Data:** Scikit-Learn (`CountVectorizer`, Cosine Similarity, K-Means, PCA), Pandas, NumPy
- **Model Persistence:** Joblib
- **Frontend & Backend:** Streamlit, SQLite
- **External API:** OMDb API (for movie posters)

---

## ⚙️ Local Setup & Run

> **Note:** Large pre-computed model artifacts (`similarity.joblib`), local databases (`users.db`), and API keys (`.env`) are excluded from version control via `.gitignore`.

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/aarush-sudo-apt/Netflix-Recommendation-System.git](https://github.com/aarush-sudo-apt/Netflix-Recommendation-System.git)
   cd Netflix-Recommendation-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate artifacts (first-time setup):**
   - Run the preprocessing/training Jupyter notebook to generate `similarity.joblib`.

4. **Configure environment variables:**
   - Create a `.env` file in the root directory and add your OMDb API key:
     ```env
     OMDB_API_KEY=your_api_key_here
     ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
