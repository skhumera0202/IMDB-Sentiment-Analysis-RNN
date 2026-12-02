
import os
import streamlit as st

from tensorflow.keras.models import load_model
from src.prediction import predict_sentiment


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="CineSense | Movie Review AI",
    page_icon="🎬",
    layout="centered"
)


# ==========================================
# 2. Custom CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #30201f 0%, transparent 30%),
        #101114;
    color: #f5f5f5;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.stTextArea textarea {
    background-color: #1b1c21 !important;
    color: white !important;
    border: 1px solid #665447 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
}

.stTextArea textarea:focus {
    border-color: #d0aa83 !important;
    box-shadow: 0 0 0 1px #d0aa83 !important;
}

.stButton > button {
    width: 100%;
    min-height: 45px;
    border-radius: 10px;
    border: 1px solid #8e7059;
    background: #252329;
    color: #e8d3bd;
    font-weight: 600;
}

.stButton > button:hover {
    border-color: #d0aa83;
    color: white;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #a77a56, #d0aa83);
    color: #171310;
    border: none;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #888;
    font-size: 13px;
    line-height: 1.8;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. Session State
# ==========================================

if "review_input" not in st.session_state:
    st.session_state.review_input = ""

if "sentiment" not in st.session_state:
    st.session_state.sentiment = None

if "score" not in st.session_state:
    st.session_state.score = None


def set_sample_review(sample):

    st.session_state.review_input = sample
    st.session_state.sentiment = None
    st.session_state.score = None


def clear_review():

    st.session_state.review_input = ""
    st.session_state.sentiment = None
    st.session_state.score = None


# ==========================================
# 4. Load Trained Model
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "imdb_sentiment_rnn.keras"
)


@st.cache_resource
def load_trained_model():

    return load_model(MODEL_PATH)


try:

    model = load_trained_model()

except Exception as error:

    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()


# ==========================================
# 5. Hero Section
# ==========================================

st.markdown(
    "<p style='text-align:center; color:#d9b99b; "
    "letter-spacing:3px; font-size:12px;'>"
    "AI POWERED · MOVIE INTELLIGENCE</p>",
    unsafe_allow_html=True
)

st.title("🎬 CineSense")

st.markdown(
    """
    <p style="
        text-align:center;
        color:#aaa6a3;
        font-size:16px;
        line-height:1.8;
    ">
        Discover the sentiment behind every movie review.<br>
        Let Artificial Intelligence understand what you feel.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. Review Input Section
# ==========================================

st.subheader("✍️ Share Your Movie Experience")

st.write(
    "Try a sample review or write your own movie experience."
)

st.markdown("**Quick Examples**")

col1, col2 = st.columns(2)

with col1:

    st.button(
        "😊 Positive Example",
        on_click=set_sample_review,
        args=(
            "The movie was amazing! The acting was excellent, "
            "the story was engaging, and I absolutely loved it.",
        )
    )

with col2:

    st.button(
        "😞 Negative Example",
        on_click=set_sample_review,
        args=(
            "The movie was boring and disappointing. "
            "The story was weak and the acting was terrible.",
        )
    )


# ==========================================
# 7. Movie Review Text Area
# ==========================================

review = st.text_area(
    "Your Movie Review",
    key="review_input",
    placeholder="Write your movie review here...",
    height=170
)

character_count = len(review)

st.caption(
    f"📝 Characters entered: {character_count}"
)


# ==========================================
# 8. Analyze and Clear Buttons
# ==========================================

col1, col2 = st.columns(2)

with col1:

    analyze_clicked = st.button(
        "✨ Analyze My Review",
        type="primary"
    )

with col2:

    st.button(
        "🗑️ Clear Review",
        on_click=clear_review
    )


# ==========================================
# 9. Prediction
# ==========================================

if analyze_clicked:

    if not review.strip():

        st.warning("Please enter a movie review first.")

    else:

        with st.spinner("Analyzing your review..."):

            try:

                sentiment, score = predict_sentiment(
                    review,
                    model
                )

                st.session_state.sentiment = sentiment
                st.session_state.score = score

            except ValueError as error:

                st.warning(str(error))

            except Exception as error:

                st.error("Something went wrong during prediction.")
                st.exception(error)


# ==========================================
# 10. Display Prediction Result
# ==========================================

if st.session_state.sentiment is not None:

    sentiment = st.session_state.sentiment
    score = st.session_state.score

    st.divider()

    st.subheader("📊 Analysis Result")

    st.markdown("**SENTIMENT DETECTED**")

    if sentiment == "Positive":

        st.success("😊 Positive Review")

        st.write(
            "The model predicts a positive sentiment."
        )

    else:

        st.error("😞 Negative Review")

        st.write(
            "The model predicts a negative sentiment."
        )

    st.markdown("### Model Score")

    st.markdown(
        f"""
        <h1 style="
            color:#d9b99b;
            font-size:38px;
            margin:0;
        ">
            {score * 100:.2f}%
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.progress(float(score))

    st.caption(
        "The model score represents the model's output "
        "for the predicted class. It is not a guarantee "
        "of prediction accuracy."
    )


# ==========================================
# 11. About CineSense
# ==========================================

st.divider()

with st.expander("ℹ️ About CineSense"):

    st.subheader("🎬 About the Project")

    st.write(
        "CineSense is an IMDB movie review sentiment "
        "analysis application powered by a "
        "Simple Recurrent Neural Network."
    )

    st.markdown("**Technologies Used**")

    st.markdown("""
    - Python
    - TensorFlow and Keras
    - Embedding Layer
    - Simple RNN
    - Streamlit
    """)

    st.markdown("**Model Performance**")

    st.metric(
        label="Test Accuracy",
        value="83.17%"
    )

    st.write("Dataset: IMDB Movie Reviews")


# ==========================================
# 12. Footer
# ==========================================

st.divider()

st.markdown(
    "<h3 style='text-align:center; color:#d9b99b;'>"
    "CineSense 🎬</h3>",
    unsafe_allow_html=True
)

st.caption(
    "Movie Review Sentiment Analysis | "
    "Built with Python, TensorFlow, Keras and Streamlit"
)

st.markdown(
    "[Explore CineSense on GitHub]"
    "(https://github.com/skhumera0202)"
)

st.markdown(
    """
    <div class="footer">
        A Deep Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
