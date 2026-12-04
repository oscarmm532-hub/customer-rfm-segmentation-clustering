import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from segmentation import run_rfm_clustering

st.set_page_config(
    page_title="RFM Customer Segmentation & PCA", page_icon="📊", layout="wide"
)

st.title("📊 Customer RFM Segmentation & Unsupervised Clustering")
st.markdown(
    "Unsupervised Machine Learning pipeline combining **RFM Feature"
    " Engineering**, **K-Means Clustering**, **Silhouette Score"
    " Optimization**, and **PCA 2D Dimensionality Reduction**."
)

with st.sidebar:
  st.header("Clustering Parameters")
  n_clusters = st.slider(
      "Number of Customer Segments (k)", min_value=2, max_value=6, value=4
  )
  st.caption(
      "Adjust k to inspect how Silhouette Score and customer personas shift."
  )

df, summary_df, eval_df, selected_sil, explained_var = run_rfm_clustering(
    n_clusters=n_clusters
)

m1, m2, m3 = st.columns(3)
m1.metric("Total Customers Segmented", f"{len(df):,}")
m2.metric(f"Silhouette Score (k = {n_clusters})", f"{selected_sil:.3f}")
m3.metric("PCA 2D Explained Variance", f"{explained_var:.1f}%")

st.divider()

col_left, col_right = st.columns([1.25, 1])

with col_left:
  st.subheader("1. PCA 2D Cluster Projection")
  fig1, ax1 = plt.subplots(figsize=(7, 4.6), dpi=150)
  palette = ["#2563eb", "#16a34a", "#dc2626", "#d97706", "#7c3aed", "#0891b2"]

  for i, seg in enumerate(summary_df["segment_label"]):
    sub = df[df["segment"] == seg]
    ax1.scatter(
        sub["pca_1"],
        sub["pca_2"],
        label=seg,
        color=palette[i % len(palette)],
        alpha=0.78,
        s=36,
        edgecolors="white",
        linewidth=0.4,
    )

  ax1.set_xlabel("Principal Component 1 (Value & Frequency Axis)")
  ax1.set_ylabel("Principal Component 2 (Recency Axis)")
  ax1.set_title(
      f"Customer Segments in PCA Space ({explained_var:.1f}% Variance)",
      fontsize=11,
      fontweight="bold",
  )
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(loc="best", fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig1)

with col_right:
  st.subheader("2. Optimal Cluster Selection (Silhouette Analysis)")
  fig2, ax2 = plt.subplots(figsize=(6, 4.6), dpi=150)
  ax2.plot(
      eval_df["k"],
      eval_df["silhouette_score"],
      marker="o",
      color="#0f172a",
      linewidth=2,
  )
  ax2.axvline(
      n_clusters,
      color="#2563eb",
      linestyle="--",
      linewidth=1.5,
      label=f"Selected k = {n_clusters}",
  )
  ax2.set_xlabel("Number of Clusters (k)")
  ax2.set_ylabel("Mean Silhouette Coefficient")
  ax2.set_title("Cluster Cohesion vs. Separation", fontsize=11, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend()
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

st.subheader("3. Actionable RFM Segment Profiles")
display_summary = summary_df[[
    "segment_label",
    "customers",
    "avg_recency_days",
    "avg_frequency",
    "avg_monetary_usd",
]].copy()
display_summary["avg_recency_days"] = display_summary["avg_recency_days"].round(1)
display_summary["avg_frequency"] = display_summary["avg_frequency"].round(1)
display_summary["avg_monetary_usd"] = display_summary["avg_monetary_usd"].round(2)

st.dataframe(
    display_summary.rename(
        columns={
            "segment_label": "Customer Segment",
            "customers": "Customers",
            "avg_recency_days": "Avg Recency (Days)",
            "avg_frequency": "Avg Frequency (Orders)",
            "avg_monetary_usd": "Avg Monetary ($)",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

csv_data = df[
    ["customer_id", "recency_days", "frequency", "monetary_usd", "segment"]
].to_csv(index=False)
st.download_button(
    label="Download Segmented Customer CSV",
    data=csv_data,
    file_name="rfm_customer_segments.csv",
    mime="text/csv",
)
