import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.signal import savgol_filter
import scipy.ndimage.filters as fi
import tempfile

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="UltraDetect", layout="wide")

# ---------------- PARAMETERS ----------------
RMIN, RMAX = 5, 60
MASK_SIZE = 3
SMOOTHNESS = 2

mask = np.array([-1]*MASK_SIZE + [1]*MASK_SIZE) / MASK_SIZE

# ---------------- CORE FUNCTIONS (UNCHANGED LOGIC) ----------------

def LoGDisc(radedge, sigma=3):
    gsize = sigma * 3
    rad = radedge + 4*sigma

    circularEdge = np.ones((2*rad+1, 2*rad+1))

    gaussian = np.zeros((2*gsize+1, 2*gsize+1))
    gaussian[gsize, gsize] = 1
    gaussian = fi.gaussian_filter(gaussian, sigma)

    LoG = cv2.Laplacian(gaussian, cv2.CV_64F)

    for i in range(-rad, rad+1):
        for j in range(-rad, rad+1):
            if math.sqrt(i*i + j*j) > radedge:
                circularEdge[i+rad, j+rad] = 0

    return cv2.filter2D(circularEdge, -1, LoG)


def templateMatching(img, tpl):
    h, w = img.shape
    th, tw = tpl.shape

    out = np.zeros_like(img, dtype=float)

    for i in range(th//2, h-th//2):
        for j in range(tw//2, w-tw//2):
            sub = img[i-th//2:i+th//2+1, j-tw//2:j+tw//2+1]
            out[i, j] = np.sum(sub * tpl)

    return out


def getStrip(img, xc, yc):
    strip = np.zeros((360, RMAX - RMIN))

    for t in range(360):
        th = 2*np.pi*t/360
        for r in range(RMIN, RMAX):
            px = int(xc + r*np.cos(th))
            py = int(yc + r*np.sin(th))

            if 0 <= px < 256 and 0 <= py < 256:
                strip[t, r-RMIN] = img[py, px]

    return strip


def getEdgeMap(strip):
    levels, nodes = strip.shape
    edge = np.zeros((levels, nodes))

    for i in range(levels):
        for j in range(MASK_SIZE, nodes-MASK_SIZE):
            edge[i, j] = np.sum(strip[i, j-MASK_SIZE:j+MASK_SIZE] * mask)

    return edge


def run_dp_pipeline(img):
    img = cv2.resize(img, (256, 256))

    tpl = LoGDisc(20, 4)
    corr = templateMatching(img, tpl)

    y, x = np.unravel_index(np.argmax(corr), corr.shape)

    strip = getStrip(img, x, y)
    edge = getEdgeMap(strip)

    edge = edge.T

    rows, cols = edge.shape
    dp = np.full((rows, cols), np.inf)
    path = np.zeros((rows, cols), dtype=int)

    dp[:, 0] = -edge[:, 0]

    for j in range(1, cols):
        for i in range(rows):

            best_cost = float('inf')
            best_k = i

            for k in range(max(0, i-1), min(rows, i+2)):
                cost = dp[k, j-1] + abs(i-k)*SMOOTHNESS

                if cost < best_cost:
                    best_cost = cost
                    best_k = k

            dp[i, j] = best_cost - edge[i, j]
            path[i, j] = best_k

    # BACKTRACK
    boundary = np.zeros(cols)

    i = np.argmin(dp[:, -1])
    boundary[-1] = i

    for j in range(cols-1, 0, -1):
        i = path[int(i), j]
        boundary[j-1] = i

    boundary = boundary.astype(int)

    # SMOOTH
    boundary = np.concatenate([boundary[-10:], boundary, boundary[:10]])
    boundary = savgol_filter(boundary, 31, 3)
    boundary = boundary[10:-10]

    # MAP BACK
    pts = []

    for t in range(360):
        th = 2*np.pi*t/360
        r = boundary[t] + RMIN

        px = int(x + r*np.cos(th))
        py = int(y + r*np.sin(th))

        pts.append((px, py))

    pts = np.array(pts)

    return img, pts, x, y


# ---------------- UI ----------------

st.title("🧠 UltraDetect - Ultrasound Boundary Detection")

tabs = st.tabs(["🏠 Home", "⚙️ Method", "📘 How it Works", "ℹ️ About"])

# -------- HOME TAB --------
with tabs[0]:
    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("Upload Ultrasound Image", type=["png", "jpg", "jpeg"])

    with col2:
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if uploaded_file:
        if st.button("🚀 Run Detection"):
            with st.spinner("Processing image..."):

                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, 0)

                img, pts, x, y = run_dp_pipeline(img)

                fig, ax = plt.subplots()
                ax.imshow(img, cmap='gray')
                ax.plot(pts[:,0], pts[:,1], 'r-', linewidth=2)
                ax.scatter([x], [y], color='blue')
                ax.set_title("Detected Boundary")

                st.pyplot(fig)


# -------- METHOD TAB --------
with tabs[1]:
    st.header("Method Used")
    st.write("""
    - Laplacian of Gaussian (LoG) for center detection  
    - Polar transformation  
    - Edge detection via intensity gradients  
    - Dynamic Programming for optimal boundary  
    """)

# -------- HOW IT WORKS --------
with tabs[2]:
    st.header("How it Works")
    st.write("""
    1. Detect approximate center using template matching  
    2. Convert image into polar coordinates  
    3. Compute edge strength along radial lines  
    4. Apply DP to find smooth boundary  
    """)

# -------- ABOUT --------
with tabs[3]:
    st.header("About")
    st.write("Built for ultrasound boundary detection using classical CV + DP.")