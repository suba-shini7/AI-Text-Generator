import streamlit as st
from transformers import pipeline

# Page settings
st.set_page_config(
    page_title="AI Text Generator",
    page_icon="🤖",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #FF7F6E;
}

/* Main title */
.main-title {
    text-align: center;
    color: black;
    font-size: 42px;
    font-weight: bold;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: white;
    font-size: 18px;
    margin-bottom: 30px;
}

/* Button */
.stButton > button {
    width: 100%;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

/* Text area */
textarea {
    border-radius: 12px !important;
}

/* Result */
.result-box {
    background-color: #fff5f3;
    padding: 20px;
    border-radius: 15px;
    border-left: 6px solid #FF6347;
    margin-top: 20px;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)


# Title
st.markdown(
    '<div class="main-title">🤖 AI Text Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">✨ Enter a sentence and let AI complete it!</div>',
    unsafe_allow_html=True
)


# Main card
st.markdown('<div class="card">', unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct"
    )

generator = load_model()


# User input
prompt = st.text_area(
    "✍️ Enter your text:",
    placeholder="Artificial Intelligence is...",
    height=120
)


# Generate button
if st.button("✨ Generate Text"):

    if prompt:

        with st.spinner("🤖 AI is generating..."):

            result = generator(
                prompt,
                max_new_tokens=100,
                num_return_sequences=1
            )

        generated_text = result[0]["generated_text"]

        st.subheader("📝 Generated Text")

        st.markdown(
            f'<div class="result-box">{generated_text}</div>',
            unsafe_allow_html=True
        )

    else:

        st.warning("⚠️ Please enter some text first!")

st.markdown('</div>', unsafe_allow_html=True)


# Footer
st.markdown(
    '<p style="text-align:center; color:white; margin-top:30px;">'
    'Powered by 🤗 Hugging Face Transformers'
    '</p>',
    unsafe_allow_html=True
)