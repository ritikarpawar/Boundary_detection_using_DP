# 🧠 UltraDetect - Ultrasound Boundary Detection using Dynamic Programming

A Streamlit web application that performs automated boundary detection on ultrasound images using Laplacian of Gaussian (LoG) seed point localization, polar coordinate unwrapping, and Dynamic Programming (DP) path optimization.

---

## ✨ Features
- 🎯 **One-Click Sample Trials**: Try boundary detection on sample ultrasound images vertically without pre-loading full images on page load.
- 📤 **Custom Image Upload**: Upload custom `.png`, `.jpg`, or `.jpeg` ultrasound scans.
- 🖼️ **Clean Visual Output**: Side-by-side view comparing original image and detected boundary.
- 🔬 **Math & Pipeline Breakdown**: Built-in interactive documentation covering equations, DP cost matrices, and clinical context.

---

## 🛠️ Tech Stack
- **Python 3.x**
- **Streamlit**
- **OpenCV & NumPy**
- **SciPy & Matplotlib**

---

## ▶️ Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/ritikarpawar/Boundary_detection_using_DP.git
cd Boundary_detection_using_DP

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit app
streamlit run app.py
```

---

## 🌐 Deploying on Render

To host this Streamlit application on **Render**:

1. Log in to [Render](https://render.com/) and click **New +** $\rightarrow$ **Web Service**.
2. Connect your GitHub repository: `ritikarpawar/Boundary_detection_using_DP`.
3. Configure the service settings:
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Click **Create Web Service**. Render will automatically build and deploy your app.