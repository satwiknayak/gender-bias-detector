import streamlit as st
import pickle

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Gender Bias Detector",
    page_icon="⚖️",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #ff4b4b, #6c63ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}
.subtitle {
    text-align: center;
    color: #666;
    margin-bottom: 30px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
}
.footer {
    text-align: center;
    color: gray;
    margin-top: 40px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">⚖️ Gender Bias Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered NLP system to detect gender-biased language</div>', unsafe_allow_html=True)

# ---------------- INPUT CARD ----------------
with st.container():
    st.subheader("✍️ Enter Text")
    user_input = st.text_area(
        "Type or paste job description / sentence:",
        height=150,
        placeholder="Example: We are looking for a strong salesman..."
    )

# ---------------- PREDICTION FUNCTION ----------------
def predict_bias(text):
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0][1]
    return pred, prob

# ---------------- BUTTON ----------------
col1, col2, col3 = st.columns([1,2,1])

with col2:
    check_btn = st.button("🔍 Analyze Text", use_container_width=True)

# ---------------- RESULT ----------------
if check_btn:
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        pred, prob = predict_bias(user_input)

        st.divider()
        st.subheader("📊 Analysis Result")

        if pred == 1:
            st.error("⚠️ Gender Biased Language Detected")
            confidence = prob
        else:
            st.success("✅ Neutral Language")
            confidence = 1 - prob

        # Confidence bar
        st.progress(float(confidence))

        st.caption(f"Confidence Score: {confidence:.2f}")

# ---------------- FOOTER ----------------
st.markdown(
    '<div class="footer">Built with ❤️ using Streamlit & Machine Learning</div>',
    unsafe_allow_html=True
)