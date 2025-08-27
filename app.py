import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

st.set_page_config(page_title="Twitter Sentiment Dashboard", layout="wide")
st.title("🐦 Twitter Sentiment Dashboard")

# ---- Load model (CardiffNLP TweetEval) ----
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mod = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return tok, mod

tokenizer, model = load_model()
labels = ["negative", "neutral", "positive"]

# ---- Helpers ----
def predict_sentiment(texts, batch_size=32, max_items=50000):
    """Run batched inference; cap items for speed."""
    texts = texts[:max_items]
    probs_all = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
    return np.vstack(probs_all)

# ---- Inputs ----
st.sidebar.header("Input")
uploaded = st.sidebar.file_uploader("Upload CSV with a 'text' column (optional)", type=["csv"])
free_text = st.sidebar.text_area("Or paste some tweets (one per line)", height=150)

data_df = None
if uploaded:
    try:
        data_df = pd.read_csv(uploaded)
    except Exception:
        st.error("Couldn't read the CSV. Make sure it's a valid UTF-8 CSV.")
        st.stop()

# Build list of texts
texts = []
if data_df is not None and "text" in data_df.columns:
    texts = data_df["text"].astype(str).tolist()
elif free_text.strip():
    texts = [t.strip() for t in free_text.split("\n") if t.strip()]
else:
    st.info("Upload a CSV with a 'text' column or paste tweets in the sidebar to begin.")
    st.stop()

# ---- Inference ----
with st.spinner("Analyzing sentiment..."):
    probs = predict_sentiment(texts)
pred_idx = probs.argmax(axis=1)
pred_labels = [labels[i] for i in pred_idx]

# Build result frame
res = pd.DataFrame({
    "text": texts,
    "neg": probs[:,0],
    "neu": probs[:,1],
    "pos": probs[:,2],
    "pred": pred_labels
})

st.success(f"Analyzed {len(res):,} tweets.")
st.dataframe(res.head(20), use_container_width=True)

# ---- Summary ----
st.subheader("Summary")
counts = res["pred"].value_counts().reindex(labels, fill_value=0)
st.plotly_chart(px.bar(counts, title="Predicted Sentiment Counts"), use_container_width=True)

# Confidence overviews
st.plotly_chart(
    px.histogram(res, x="pos", nbins=30, title="Positive probability distribution"),
    use_container_width=True
)

# ---- Optional: time / topic splits if columns exist ----
extra_cols = []
if uploaded and data_df is not None:
    data_df = data_df.reset_index(drop=True)
    res = pd.concat([data_df, res], axis=1)
    if "date" in res.columns:
        try:
            res["date"] = pd.to_datetime(res["date"], errors="coerce")
            daily = res.dropna(subset=["date"]).groupby(res["date"].dt.date)["pos"].mean().reset_index(name="avg_positive")
            st.subheader("Trend Over Time")
            if len(daily):
                st.plotly_chart(px.line(daily, x="date", y="avg_positive", markers=True,
                                        title="Average positive score over time"), use_container_width=True)
                extra_cols.append("date")
        except Exception:
            pass
    if "topic" in res.columns:
        st.subheader("Topics / Brands by Sentiment")
        topic_chart = res.groupby(["topic","pred"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(topic_chart, x="topic", y="count", color="pred", barmode="group",
                               title="Sentiment by topic/brand"), use_container_width=True)
        extra_cols.append("topic")

# ---- Download results ----
st.subheader("Download Results")
st.download_button("Download predictions as CSV", res.to_csv(index=False).encode("utf-8"), file_name="sentiment_results.csv", mime="text/csv")

# ---- Tips ----
st.caption("Tips: Include optional columns like 'date' or 'topic' in your CSV to unlock time trends and brand comparisons.")
