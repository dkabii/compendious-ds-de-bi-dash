# full data pipeline

import pyreadstat
import pyreadstat
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

file_path = 'data/Explicato_HR_final.sav' 
df, meta = pyreadstat.read_sav(file_path)
for c in ['respid','status']:
    if c in df.columns: df = df.drop(columns=c)

# separate numeric / categorical columns
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()

# numeric columns: filter, impute
X_num = df[num_cols].copy()
X_num = X_num.loc[:, X_num.isna().mean() <= 0.70]
X_num = X_num.loc[:, X_num.nunique(dropna=True) > 1]
imp_num = SimpleImputer(strategy='median')
X_num_imp = pd.DataFrame(imp_num.fit_transform(X_num), columns=X_num.columns)

# categorical columns: impute most_frequent and one-hot encode (drop binary)
if len(cat_cols) > 0:
    imp_cat = SimpleImputer(strategy='most_frequent')
    X_cat_imp = pd.DataFrame(imp_cat.fit_transform(df[cat_cols]), columns=cat_cols)
    enc = OneHotEncoder(drop='if_binary', sparse_output=False, handle_unknown='ignore')
    X_cat_oh = pd.DataFrame(enc.fit_transform(X_cat_imp), columns=enc.get_feature_names_out(cat_cols))
    X_cat_oh.index = X_num_imp.index
else:
    X_cat_oh = pd.DataFrame(index=X_num_imp.index)

# combine
X_full = pd.concat([X_num_imp, X_cat_oh], axis=1)

# select top-N by variance (dynamic)
X_full_filled = X_full.fillna(X_full.median())
variances = X_full_filled.var().sort_values(ascending=False)
topN = 60
selected_features = variances.head(topN).index.tolist()
X_sel = X_full[selected_features]

# scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel)

# PCA
pca = PCA(n_components=0.50, svd_solver='full', random_state=42)
X_pca = pca.fit_transform(X_scaled)

# KMeans silhouette for k=2..6 (choose best)
sil_scores = {}
for k in range(2,7):
    km = KMeans(n_clusters=k, random_state=42, n_init=5, max_iter=200)
    labels = km.fit_predict(X_pca)
    sil_scores[k] = float(silhouette_score(X_pca, labels))
best_k = max(sil_scores, key=sil_scores.get)

km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels_final = km_final.fit_predict(X_pca)
df['cluster'] = labels_final

# Save outputs
df[['cluster']].to_csv("data/outfiles/cluster_assignments_full_version.csv", index=False)
cluster_means = df.groupby('cluster')[selected_features].mean()
cluster_means.to_csv("data/outfiles/cluster_means_full_version.csv")
overall = X_sel.mean()
z_scores = (cluster_means - overall) / X_sel.std().replace(0, np.nan)
z_scores.to_csv("data/outfiles/cluster_zscores_full_version.csv")

pca_coords = pd.DataFrame(X_pca[:, :3], columns=["PC1", "PC2", "PC3"])
# add respondent IDs if available
pca_coords["respondent_id"] = df.index
pca_coords["cluster"] = labels_final  # from your clustering step
pca_coords.to_csv("data/outfiles/pca_coords_full_version.csv", index=False)

# PCA loadings and top contributors
loadings = pd.DataFrame(pca.components_.T, index=selected_features, columns=[f"PC{i+1}" for i in range(pca.n_components_)])
loadings.to_csv("data/outfiles/pca_loadings_full_version.csv")

# visualize: cluster sizes, PCA 2D/3D, loadings heatmap, top vars per cluster
plt.ioff()
cluster_sizes = df['cluster'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6,4)); cluster_sizes.plot(kind='bar', ax=ax)
ax.set_title("Cluster sizes")
fig.savefig("data/outfiles/cluster_sizes_full_version.png")
plt.close(fig)

# PCA scatter
pc1_var = pca.explained_variance_ratio_[0]*100
pc2_var = pca.explained_variance_ratio_[1]*100
fig, ax = plt.subplots(figsize=(8,6))
for cl in sorted(np.unique(labels_final)):
    mask = labels_final==cl
    ax.scatter(X_pca[mask,0], X_pca[mask,1], label=f"Cluster {cl}", alpha=0.6, s=18)
ax.set_xlabel(f"PC1 ({pc1_var:.1f}%)"); ax.set_ylabel(f"PC2 ({pc2_var:.1f}%)"); ax.set_title("PCA 2D - full")
ax.legend(); fig.savefig("data/outfiles/pca_full_version_2d.png"); plt.close(fig)

# 3D scatter
fig = plt.figure(figsize=(8,6)); ax3 = fig.add_subplot(111, projection='3d')
pc3_var = pca.explained_variance_ratio_[2]*100 if pca.n_components_>2 else 0
for cl in sorted(np.unique(labels_final)):
    mask = labels_final==cl
    ax3.scatter(X_pca[mask,0], X_pca[mask,1], X_pca[mask,2] if X_pca.shape[1]>2 else np.zeros(mask.sum()), label=f"Cluster {cl}", alpha=0.6, s=18)
ax3.set_xlabel(f"PC1 ({pc1_var:.1f}%)"); ax3.set_ylabel(f"PC2 ({pc2_var:.1f}%)"); ax3.set_zlabel(f"PC3 ({pc3_var:.1f}%)")
ax3.set_title("PCA 3D - full"); ax3.legend()
fig.savefig("data/outfiles/pca_full_version_3d.png")
plt.close(fig)

# heatmap of first PCs
nshow = min(6, loadings.shape[1])
fig, ax = plt.subplots(figsize=(12,8)); sns.heatmap(loadings.iloc[:, :nshow], cmap="coolwarm", center=0, ax=ax)
ax.set_title("PCA loadings")
fig.savefig("data/outfiles/pca_loadings_heatmap_full_version.png"); plt.close(fig)
