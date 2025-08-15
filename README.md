# 🩺 Breast Cancer Detection using K-Means Clustering

An interactive **Machine Learning web app** built with **Streamlit** that uses **K-Means Clustering** on the Breast Cancer dataset to classify tumors as **Malignant** or **Benign**.  
The app provides **data visualizations**, **evaluation metrics**, and a **user prediction feature**.

---

## 📌 Features
- 📄 **Dataset Preview** with shape and feature details
- 📊 **Evaluation Metrics** (Accuracy, Silhouette Score, Confusion Matrix, Classification Report)
- 🎨 **Interactive Visualizations**:
  - Clustering results (PCA plot)
  - True labels plot
  - Centroids visualization
- 🔮 **Prediction Tool**:
  - User inputs tumor measurement values
  - Model predicts **Malignant** or **Benign**
- 🌐 **Deployable** to Streamlit Cloud

---

## 📊 Dataset
The dataset is the **Breast Cancer Wisconsin dataset** from `sklearn.datasets`.

**Features:**  
- 30 numeric features describing tumor measurements (e.g., radius mean, texture mean, area mean, etc.)

**Target Classes:**  
- `0` → Malignant  
- `1` → Benign  




---

## ⚙️ Installation & Usage

### 1️⃣ Clone the Repository
git clone https://github.com/Dhanush200401/kmeans-breast-cancer.git
cd kmeans-breast-cancer

2️⃣ Install Dependencies

pip install -r requirements.txt


3️⃣ Run the Streamlit App

streamlit run app.py