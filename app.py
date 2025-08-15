import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report, silhouette_score, accuracy_score


# ------------------------
# Load and scale dataset
# ------------------------
@st.cache_data
def load_and_scale_data():
    data = load_breast_cancer()
    X = data.data
    y = data.target
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    df = pd.DataFrame(X, columns=data.feature_names)
    df["Target"] = y
    return X_scaled, y, df, data


# ------------------------
# Apply KMeans
# ------------------------
def apply_kmeans(X_scaled, n_clusters, random_state=42):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    y_pred = kmeans.fit_predict(X_scaled)
    return y_pred, kmeans


# ------------------------
# PCA for plotting
# ------------------------
def pca_transform(X_scaled, kmeans, n_components=2):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    centers = pca.transform(kmeans.cluster_centers_)
    return X_pca, centers


# ------------------------
# Streamlit UI
# ------------------------
st.set_page_config(page_title="K-Means Breast Cancer Clustering", layout="wide")
st.title("🔬 K-Means Clustering - Breast Cancer Dataset")

# Sidebar options
st.sidebar.header("⚙️ Settings")
st.sidebar.write("Number of clusters is fixed to 2 for this dataset.")
n_clusters = 2


# Load dataset
X_scaled, y_true, df, data = load_and_scale_data()

# Show dataset
with st.expander("📄 Dataset Preview"):
    st.dataframe(df.head())
    st.write(f"**Shape:** {df.shape}")
    st.write(f"**Target names:** {list(data.target_names)}")

# Apply clustering
y_pred, kmeans_model = apply_kmeans(X_scaled, n_clusters)
X_pca, centers = pca_transform(X_scaled, kmeans_model)

# Metrics
cm = confusion_matrix(y_true, y_pred)
acc = accuracy_score(y_true, y_pred)
silhouette = silhouette_score(X_scaled, y_pred)
report = classification_report(y_true, y_pred, target_names=data.target_names, output_dict=True)

st.subheader("📊 Evaluation Metrics")
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{acc:.4f}")
col2.metric("Silhouette Score", f"{silhouette:.4f}")
col3.metric("Total Clusters", n_clusters)

# Confusion Matrix Plot
st.subheader("🔍 Confusion Matrix")
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=data.target_names, yticklabels=data.target_names, ax=ax_cm)
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("True")
st.pyplot(fig_cm)

st.subheader("🔮 Predict for User Input")

# Show prediction form
with st.form("prediction_form"):
    st.write("Enter the values for each feature:")
    user_data = []
    for feature in data.feature_names:
        value = st.number_input(f"{feature}", value=float(df[feature].mean()))
        user_data.append(value)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Convert to DataFrame
    user_df = pd.DataFrame([user_data], columns=data.feature_names)
    
    # Scale the input
    scaler = StandardScaler()
    scaler.fit(df[data.feature_names])  # fit on original dataset
    user_scaled = scaler.transform(user_df)

    # Predict cluster
    cluster = kmeans_model.predict(user_scaled)[0]

    # Map cluster to label
    # Find which cluster is malignant or benign
    from collections import Counter
    mapping = {}
    for c in range(n_clusters):
        labels_in_cluster = y_true[y_pred == c]
        most_common = Counter(labels_in_cluster).most_common(1)[0][0]
        mapping[c] = data.target_names[most_common]

    result_label = mapping[cluster]

    st.success(f"✅ The model predicts: **{result_label}**")


# Classification Report
st.subheader("📑 Classification Report")
st.dataframe(pd.DataFrame(report).transpose())

# PCA Scatter Plots
st.subheader("📈 Visualizations")
df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["Cluster"] = y_pred
df_pca["True Label"] = y_true

# 1. Clustering
fig1, ax1 = plt.subplots()
sns.scatterplot(data=df_pca, x="PC1", y="PC2", hue="Cluster", palette="Set1", s=100, edgecolor='black', alpha=0.7, ax=ax1)
ax1.set_title("K-Means Clustering")
st.pyplot(fig1)

# 2. True Labels
fig2, ax2 = plt.subplots()
sns.scatterplot(data=df_pca, x="PC1", y="PC2", hue="True Label", palette="coolwarm", s=100, edgecolor='black', alpha=0.7, ax=ax2)
ax2.set_title("True Labels")
st.pyplot(fig2)

# 3. Clustering with Centroids
fig3, ax3 = plt.subplots()
sns.scatterplot(data=df_pca, x="PC1", y="PC2", hue="Cluster", palette="Set1", s=100, edgecolor='black', alpha=0.7, ax=ax3)
ax3.scatter(centers[:, 0], centers[:, 1], s=200, c='red', marker='X', label='Centroids')
ax3.set_title("K-Means with Centroids")
ax3.legend()
st.pyplot(fig3)

st.success("✅ Clustering completed!")
