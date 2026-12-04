# Customer RFM Segmentation & Unsupervised Clustering

An interactive customer analytics and unsupervised Machine Learning application built with **Python**, **Scikit-Learn**, **Matplotlib**, and **Streamlit** that segments customers using **RFM (Recency, Frequency, Monetary)** feature engineering, **K-Means clustering**, **Silhouette Score optimization**, and **PCA 2D dimensionality reduction**.

🚀 **Live Demo:** [Try the Interactive Customer Segmentation App Here](https://oscar-rfm-clustering.streamlit.app/)

## Pipeline Architecture
```mermaid
flowchart LR
    A[Customer Purchase History<br/>Recency • Frequency • Monetary] --> B[Log Transform & Scaling<br/>log1p + StandardScaler]
    B --> C[K-Means Clustering<br/>Silhouette Score Optimization]
    C --> D[PCA 2D & Streamlit App<br/>Personas & CSV Export]
```

## Project Structure
* `src/segmentation.py` — Generates RFM behavioral metrics, applies log-transformation and Z-score normalization, benchmarks cluster counts ($k = 2 \dots 7$) via Silhouette Score, trains K-Means, and projects segments onto a 2D PCA plane.
* `app.py` — Interactive Streamlit dashboard enabling dynamic cluster count tuning, PCA scatter exploration, Silhouette curve inspection, and segmented CSV export.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Skewness-Aware Preprocessing:** Applies `np.log1p` prior to standardization so heavy-tailed monetary and frequency distributions do not distort Euclidean distance calculations in K-Means.
* **Quantitative Cluster Validation:** Evaluates cohesion and separation across candidate $k$ values using the mean **Silhouette Coefficient**.
* **Interpretable Business Personas:** Automatically ranks clusters by monetary value and recency into actionable marketing segments (*Champions*, *Loyal Customers*, *New / Promising*, and *At-Risk / Hibernating*).

<img width="925" height="399" alt="image" src="https://github.com/user-attachments/assets/9e24d39e-7ca9-4ced-9d02-adef6c7cdcfe" />

