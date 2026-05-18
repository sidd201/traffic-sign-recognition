import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import matplotlib.pyplot as plt
import os

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

# ─── Load Model & Class Names ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('traffic_sign_model.h5', compile=False)
    return model

@st.cache_data
def load_class_names():
    with open('class_names.json', 'r') as f:
        return json.load(f)

# ─── UI Header ─────────────────────────────────────────────────────────────────
st.title("🚦 Traffic Sign Recognition")
st.markdown("**CNN model trained on 58 traffic sign classes using TensorFlow-Keras**")
st.markdown("---")

# ─── Load Model ────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    try:
        model = load_model()
        class_names = load_class_names()
        st.success(f"Model loaded! Recognizes **{len(class_names)} traffic sign classes**")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

# ─── Upload Section ────────────────────────────────────────────────────────────
st.markdown("### Upload a Traffic Sign Image")
uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Show image
    col1, col2 = st.columns([1, 1])
    with col1:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 224, 224, 3)

    # Predict
    with st.spinner("Analyzing image..."):
        predictions = model.predict(img_array, verbose=0)[0]

    # Get top 5 predictions
    top5_idx = np.argsort(predictions)[::-1][:5]
    top5_conf = predictions[top5_idx]
    top5_names = [class_names[i] for i in top5_idx]

    with col2:
        st.markdown("### 🎯 Prediction Result")

        # Top prediction
        conf_pct = top5_conf[0] * 100
        if conf_pct >= 80:
            st.success(f"**{top5_names[0]}**")
        elif conf_pct >= 50:
            st.warning(f"**{top5_names[0]}**")
        else:
            st.error(f"**{top5_names[0]}** (Low confidence)")

        st.metric("Confidence", f"{conf_pct:.1f}%")

    st.markdown("---")

    # Top 5 predictions bar chart
    st.markdown("### 📊 Top 5 Predictions")

    fig, ax = plt.subplots(figsize=(9, 4))

    colors = []
    for c in top5_conf[::-1]:
        if c >= 0.8:
            colors.append('#2ecc71')
        elif c >= 0.5:
            colors.append('#f39c12')
        else:
            colors.append('#e74c3c')

    bars = ax.barh(
        [n[:30] for n in top5_names[::-1]],
        top5_conf[::-1] * 100,
        color=colors,
        edgecolor='white',
        height=0.6
    )

    # Add percentage labels on bars
    for bar, conf in zip(bars, top5_conf[::-1]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f'{conf*100:.1f}%',
            va='center',
            fontsize=11,
            fontweight='bold'
        )

    ax.set_xlabel('Confidence (%)', fontsize=11)
    ax.set_xlim(0, 110)
    ax.set_title('Prediction Confidence (Top 5)', fontsize=13, fontweight='bold')
    ax.axvline(x=80, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='80% threshold')
    ax.legend(fontsize=9)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()

    st.pyplot(fig)

    # Extra info
    with st.expander("📋 All class probabilities"):
        all_probs = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}
        sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
        prob_df_data = {
            "Traffic Sign": list(sorted_probs.keys()),
            "Confidence (%)": [f"{v*100:.2f}%" for v in sorted_probs.values()]
        }
        import pandas as pd
        st.dataframe(pd.DataFrame(prob_df_data), use_container_width=True)

# ─── About Section ─────────────────────────────────────────────────────────────
else:
    st.info("👆 Upload a traffic sign image above to get started")

    st.markdown("---")
    st.markdown("### 📌 About This Model")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Model Type", "CNN")
    with col2:
        st.metric("Classes", "58")
    with col3:
        st.metric("Input Size", "224×224")

    st.markdown("""
    **Architecture:**
    - 4 Convolutional blocks (Conv2D + MaxPooling)
    - Data augmentation (flip, rotation, zoom)
    - Dropout regularization (0.2)
    - Softmax output layer (58 classes)

    **Training:**
    - Optimizer: Adam
    - Loss: Sparse Categorical Crossentropy
    - Early stopping with best weights restoration
    """)

# ─── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray; font-size:13px'>"
    "Built with TensorFlow-Keras + Streamlit | "
    "Traffic Sign Recognition CNN"
    "</div>",
    unsafe_allow_html=True
)