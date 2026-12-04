import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def generate_rfm_dataset(n_customers: int = 450) -> pd.DataFrame:
  """Simula métricas RFM (Recency, Frequency, Monetary) de clientes de e-commerce."""
  np.random.seed(42)

  # 4 perfiles naturales de comportamiento de compra
  n1 = int(n_customers * 0.22)  # Champions (recientes, frecuentes, alto gasto)
  n2 = int(n_customers * 0.33)  # Loyal / Regulars
  n3 = int(n_customers * 0.25)  # At-Risk / Hibernating
  n4 = n_customers - (n1 + n2 + n3)  # New / Low-Spend Promising

  c1 = pd.DataFrame({
      "recency_days": np.random.randint(1, 18, n1),
      "frequency": np.random.randint(14, 32, n1),
      "monetary_usd": np.round(np.random.normal(1450, 260, n1).clip(800, 2400), 2),
  })
  c2 = pd.DataFrame({
      "recency_days": np.random.randint(15, 55, n2),
      "frequency": np.random.randint(6, 15, n2),
      "monetary_usd": np.round(np.random.normal(580, 140, n2).clip(250, 950), 2),
  })
  c3 = pd.DataFrame({
      "recency_days": np.random.randint(110, 240, n3),
      "frequency": np.random.randint(1, 5, n3),
      "monetary_usd": np.round(np.random.normal(190, 75, n3).clip(40, 420), 2),
  })
  c4 = pd.DataFrame({
      "recency_days": np.random.randint(5, 40, n4),
      "frequency": np.random.randint(1, 4, n4),
      "monetary_usd": np.round(np.random.normal(140, 55, n4).clip(30, 320), 2),
  })

  df = pd.concat([c1, c2, c3, c4], ignore_index=True)
  df = df.sample(frac=1, random_state=42).reset_index(drop=True)
  df.insert(0, "customer_id", [f"CUST-{1001 + i}" for i in range(len(df))])
  return df


def run_rfm_clustering(n_clusters: int = 4):
  df = generate_rfm_dataset()
  features = ["recency_days", "frequency", "monetary_usd"]

  # Transformación logarítmica suave + estandarización Z-score para mitigar asimetría
  X_log = np.log1p(df[features])
  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X_log)

  # Evaluar Silhouette Score para k = 2..7
  k_range = list(range(2, 8))
  silhouette_scores = []
  inertias = []
  for k in k_range:
    km_temp = KMeans(n_clusters=k, n_init=15, random_state=42)
    labels_temp = km_temp.fit_predict(X_scaled)
    silhouette_scores.append(round(float(silhouette_score(X_scaled, labels_temp)), 4))
    inertias.append(round(float(km_temp.inertia_), 2))

  eval_df = pd.DataFrame({
      "k": k_range,
      "silhouette_score": silhouette_scores,
      "inertia": inertias,
  })

  # Entrenar modelo K-Means seleccionado
  kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=42)
  df["cluster"] = kmeans.fit_predict(X_scaled)
  selected_sil = round(float(silhouette_score(X_scaled, df["cluster"])), 4)

  # Proyección 2D mediante PCA para visualización
  pca = PCA(n_components=2, random_state=42)
  coords = pca.fit_transform(X_scaled)
  df["pca_1"] = coords[:, 0]
  df["pca_2"] = coords[:, 1]
  explained_var = round(float(pca.explained_variance_ratio_.sum() * 100), 1)

  # Perfil promedio por clúster ordenado por valor monetario
  summary_df = (
      df.groupby("cluster", as_index=False)
      .agg(
          customers=("customer_id", "count"),
          avg_recency_days=("recency_days", "mean"),
          avg_frequency=("frequency", "mean"),
          avg_monetary_usd=("monetary_usd", "mean"),
      )
      .sort_values(by="avg_monetary_usd", ascending=False)
      .reset_index(drop=True)
  )

  # Asignar etiquetas de negocio dinámicas según ranking de valor y recencia
  segment_names = []
  for idx, row in summary_df.iterrows():
    if idx == 0:
      segment_names.append("Champions (High Value)")
    elif row["avg_recency_days"] > 90:
      segment_names.append("At-Risk / Hibernating")
    elif row["avg_frequency"] >= 5:
      segment_names.append("Loyal Customers")
    else:
      segment_names.append("New / Promising")

  summary_df["segment_label"] = segment_names
  label_map = dict(zip(summary_df["cluster"], summary_df["segment_label"]))
  df["segment"] = df["cluster"].map(label_map)

  return df, summary_df, eval_df, selected_sil, explained_var


if __name__ == "__main__":
  segmented_df, profile_df, sil_df, sil_val, var_pct = run_rfm_clustering(n_clusters=4)
  print(f"Silhouette Score (k=4): {sil_val} | PCA 2D Variance Explained: {var_pct}%")
  print("\nCluster Profiles:\n", profile_df.to_string(index=False))
