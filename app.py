"""Streamlit frontend for the Dubai rental estimator and neighborhood guide."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.azure_openai_client import generate_answer
from src.predict import predict_rent
from src.rag_pipeline import GuideIndex
from src.train_model import train_model


NEIGHBORHOODS = [
    "Dubai Marina",
    "Jumeirah Village Circle (JVC)",
    "Downtown Dubai",
    "Business Bay",
    "Deira",
    "Al Barsha",
]
PROPERTY_TYPES = ["Apartment", "Villa", "Townhouse"]

st.set_page_config(
    page_title="Dubai Neighborhood & Rent Estimator",
    page_icon="🏙️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .hero { background: linear-gradient(135deg,#123f67,#1b6a88); color:white;
             padding: 2rem; border-radius: 18px; margin-bottom: 1.2rem; }
    .metric-card { background:white; border-radius:14px; padding:1.1rem;
                   border:1px solid #e6edf3; box-shadow: 0 4px 14px rgba(20,61,92,.06); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>Dubai Neighborhood &amp; Rent Estimator + Guide</h1>'
    '<p>Machine-learning rent estimates and a retrieved neighborhood knowledge guide.</p></div>',
    unsafe_allow_html=True,
)

tabs = st.tabs(["🏠 Rent Estimator", "💬 Neighborhood AI Guide", "ℹ️ About & Methodology"])

with tabs[0]:
    col1, col2 = st.columns([1, 1])
    with col1:
        neighborhood = st.selectbox("Neighborhood", NEIGHBORHOODS)
        property_type = st.selectbox("Property type", PROPERTY_TYPES)
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=2, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
        size_sqft = st.number_input("Property size (sq ft)", min_value=250, max_value=20_000, value=1_000, step=50)

        if st.button("Predict Rent", type="primary", use_container_width=True):
            try:
                annual = predict_rent(
                    {
                        "Neighborhood": neighborhood,
                        "PropertyType": property_type,
                        "Bedrooms": bedrooms,
                        "Bathrooms": bathrooms,
                        "SizeSqFt": size_sqft,
                    }
                )
                st.session_state["annual_rent"] = annual
            except FileNotFoundError:
                try:
                    metrics, _ = train_model("data/rent_dataset.csv")
                    st.success("The included synthetic sample model was trained successfully.")
                    annual = predict_rent(
                        {
                            "Neighborhood": neighborhood,
                            "PropertyType": property_type,
                            "Bedrooms": bedrooms,
                            "Bathrooms": bathrooms,
                            "SizeSqFt": size_sqft,
                        }
                    )
                    st.session_state["annual_rent"] = annual
                except Exception as exc:
                    st.error(f"Unable to train or load the model: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with col2:
        annual = st.session_state.get("annual_rent")
        if annual:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Estimated annual rent", f"AED {annual:,.0f}")
            st.metric("Estimated monthly equivalent", f"AED {annual / 12:,.0f}")
            st.markdown(
                "This estimate is produced by a Random Forest model from the supplied input features."
            )
            st.markdown(
                "**Disclaimer:** This is an estimate, not a guaranteed market price or valuation."
            )
            st.markdown("</div>", unsafe_allow_html=True)

        metrics_path = Path("models/evaluation_metrics.json")
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            st.subheader("Model evaluation")
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE (AED)", f"{metrics.get('MAE', 0):,.0f}")
            m2.metric("RMSE (AED)", f"{metrics.get('RMSE', 0):,.0f}")
            m3.metric("R²", f"{metrics.get('R2', 0):.3f}")
        else:
            st.info("Model evaluation metrics appear after training the model.")

with tabs[1]:
    st.subheader("Neighborhood knowledge assistant")
    st.caption("Answers are grounded in local guide documents and cite retrieved sources.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                st.markdown("**Sources**")
                for citation in message["citations"]:
                    page = f", page {citation['page']}" if citation.get("page") else ""
                    st.markdown(f"- {citation['document']}, chunk {citation['chunk']}{page}")

    question = st.chat_input("Ask about a Dubai neighborhood...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        try:
            index = GuideIndex()
            sources = index.retrieve(question, top_k=4)
            result = generate_answer(question, sources)
        except Exception as exc:
            result = {
                "answer": f"I could not complete retrieval: {exc}",
                "mode": "local_fallback",
                "citations": [],
            }

        mode_label = "Azure OpenAI" if result["mode"] == "azure_openai" else "Local fallback"
        content = f"*Mode: {mode_label}*\n\n{result['answer']}"
        st.session_state.chat_history.append(
            {"role": "assistant", "content": content, "citations": result["citations"]}
        )
        with st.chat_message("assistant"):
            st.markdown(content)
            if result["citations"]:
                st.markdown("**Sources**")
                for citation in result["citations"]:
                    page = f", page {citation['page']}" if citation.get("page") else ""
                    st.markdown(f"- {citation['document']}, chunk {citation['chunk']}{page}")

with tabs[2]:
    st.subheader("Project objectives")
    st.write(
        "This capstone combines a Random Forest rental estimator with retrieval-augmented "
        "generation for neighborhood guidance."
    )

    st.subheader("ML methodology")
    st.markdown(
        """
- Required fields are validated, invalid values are removed, and missing values are handled.
- Categorical variables use one-hot encoding; preprocessing is fitted only on training data.
- The 80/20 data split uses a fixed seed of 42.
- A RandomForestRegressor is serialized with Joblib.
- MAE, RMSE, and R² are reported only from measured test performance.
"""
    )

    st.subheader("RAG architecture")
    st.markdown(
        """
TXT/PDF documents are extracted, chunked, embedded with a local Sentence Transformers model,
and stored in ChromaDB. Relevant chunks are retrieved for a question and passed to Azure OpenAI
with a grounding policy. Without Azure configuration or service access, the app transparently
returns retrieved guide excerpts and their citations.
"""
    )

    st.subheader("Data and limitations")
    st.warning(
        "The included rental CSV is labelled synthetic sample data for pipeline testing, "
        "not real market evidence. Replace it with an appropriately licensed public dataset "
        "before drawing project conclusions."
    )
    st.markdown(
        """
Rental estimates can reflect dataset bias and may not capture taxes, service charges,
view premiums, furnishings, building quality, or short-term market changes.
Retrieved guide text can also become outdated. Human review is required.
"""
    )
