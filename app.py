from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from model import (
    build_cluster_summary,
    build_document_features,
    build_pair_analysis,
    cluster_assignments,
    detect_outliers,
    train_model_bundle,
)
from preprocess import preprocess_assignments
from utils import (
    build_similarity_table,
    deduplicate_assignments,
    format_percentage,
    highlight_terms_html,
    parse_assignment_blocks,
    parse_uploaded_files,
    risk_color,
    SUPPORTED_UPLOAD_TYPES,
)


st.set_page_config(page_title="AI-Based Academic Integrity Analyzer", page_icon="AI", layout="wide")

CUSTOM_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(189, 228, 255, 0.45), transparent 28%),
            radial-gradient(circle at top right, rgba(247, 211, 134, 0.35), transparent 24%),
            linear-gradient(180deg, #f7fafc 0%, #eef4f8 100%);
    }
    .hero-card, .info-card {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 22px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
        backdrop-filter: blur(12px);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: #475569;
        font-size: 1rem;
        line-height: 1.6;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.92);
        border-radius: 20px;
        padding: 1rem 1.1rem;
        border: 1px solid rgba(15, 23, 42, 0.06);
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
    }
    .alert-box {
        border-radius: 18px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.8rem;
        color: white;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def run_analysis(assignments_payload: tuple, selected_model: str, similarity_threshold: float):
    assignments = [dict(item) for item in assignments_payload]
    processed = preprocess_assignments(assignments)
    non_empty = [item for item in processed if not item["is_empty"]]

    if len(non_empty) < 2:
        return {"processed": processed, "non_empty": non_empty}

    document_features = build_document_features(non_empty)
    model_bundle = train_model_bundle([item["original_text"] for item in non_empty])
    cluster_labels = cluster_assignments(document_features["reduced_points"])
    outlier_flags = detect_outliers(document_features["tfidf_matrix"], document_features["feature_frame"])
    pair_analysis = build_pair_analysis(
        processed_assignments=non_empty,
        similarity_matrix=document_features["similarity_matrix"],
        model_bundle=model_bundle,
        selected_model=selected_model,
        threshold=similarity_threshold,
    )
    cluster_summary = build_cluster_summary(
        labels=document_features["labels"],
        cluster_labels=cluster_labels,
        similarity_matrix=document_features["similarity_matrix"],
    )

    enriched_assignments = []
    for index, item in enumerate(non_empty):
        enriched_assignments.append(
            {
                **item,
                "cluster": int(cluster_labels[index]) + 1 if len(cluster_labels) else 1,
                "outlier_flag": int(outlier_flags[index]) if len(outlier_flags) else 1,
                "x": float(document_features["reduced_points"][index, 0]),
                "y": float(document_features["reduced_points"][index, 1]),
            }
        )

    return {
        "processed": processed,
        "non_empty": non_empty,
        "document_features": document_features,
        "model_bundle": model_bundle,
        "pair_analysis": pair_analysis,
        "cluster_summary": cluster_summary,
        "enriched_assignments": enriched_assignments,
    }


st.sidebar.title("Investigation Controls")
similarity_threshold = st.sidebar.slider("Similarity threshold", 0.30, 0.95, 0.72, 0.01)
selected_model = st.sidebar.selectbox("Risk scoring model", ["Logistic Regression", "Random Forest", "Neural Network"])
st.sidebar.caption("Tip: separate pasted assignments with blank lines.")

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">AI-Based Academic Integrity Analyzer</div>
        <div class="hero-subtitle">
            Premium NLP, clustering, explainable ML, and anomaly detection for academic submissions.
            Paste multiple assignments or upload text files to compare students, surface suspicious overlap,
            and review interpretable risk signals.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
left_col, right_col = st.columns([1.45, 1.0], gap="large")

with left_col:
    st.subheader("Assignment Intake")
    st.caption("Use `Student Name:: assignment text` or a label line ending with `:` before the content.")
    input_text = st.text_area(
        "Paste assignments",
        height=280,
        placeholder=(
            "Student A:: Machine learning helps institutions monitor performance and predict student outcomes.\n\n"
            "Student B:: Machine learning helps institutions monitor academic performance and predict outcomes with dashboards.\n\n"
            "Student C:: Renewable energy policy shapes emissions targets and long-term sustainability planning."
        ),
    )

with right_col:
    st.subheader("File Upload")
    uploaded_files = st.file_uploader(
        "Upload submissions",
        type=SUPPORTED_UPLOAD_TYPES,
        accept_multiple_files=True,
        help="Supported formats: TXT, PDF, DOCX, DOC, PPTX, XLSX, CSV, MD, and RTF.",
    )
    st.markdown(
        """
        <div class="info-card">
            <strong>What this app does</strong><br/>
            1. Cleans and tokenizes student text with NLTK.<br/>
            2. Builds TF-IDF vectors plus handcrafted overlap features.<br/>
            3. Compares supervised, neural, and unsupervised signals.<br/>
            4. Produces explainable cheating alerts with risk percentages.
        </div>
        """,
        unsafe_allow_html=True,
    )

assignments_from_text = parse_assignment_blocks(input_text)
assignments_from_files, skipped_files = parse_uploaded_files(uploaded_files)
all_assignments = deduplicate_assignments(assignments_from_text + assignments_from_files)
assignments_payload = tuple({"id": item["id"], "label": item["label"], "text": item["text"]} for item in all_assignments)

analysis_results = run_analysis(assignments_payload, selected_model, similarity_threshold)
valid_assignments = analysis_results.get("non_empty", [])

st.write("")
metric_columns = st.columns(4)
metric_columns[0].markdown(f"<div class='metric-card'><strong>Submissions loaded</strong><br/><span style='font-size:1.65rem;'>{len(all_assignments)}</span></div>", unsafe_allow_html=True)
metric_columns[1].markdown(f"<div class='metric-card'><strong>Valid after cleaning</strong><br/><span style='font-size:1.65rem;'>{len(valid_assignments)}</span></div>", unsafe_allow_html=True)

if len(valid_assignments) >= 2:
    pair_frame = analysis_results["pair_analysis"]
    high_risk_count = int((pair_frame["Risk Score"] >= 80).sum())
    max_risk = float(pair_frame["Risk Score"].max()) if not pair_frame.empty else 0.0
else:
    high_risk_count = 0
    max_risk = 0.0

metric_columns[2].markdown(f"<div class='metric-card'><strong>High-risk pairs</strong><br/><span style='font-size:1.65rem;'>{high_risk_count}</span></div>", unsafe_allow_html=True)
metric_columns[3].markdown(f"<div class='metric-card'><strong>Peak risk score</strong><br/><span style='font-size:1.65rem;'>{max_risk:.1f}%</span></div>", unsafe_allow_html=True)

empty_entries = [item for item in analysis_results["processed"] if item["is_empty"]]
if skipped_files:
    st.warning("These uploaded files could not be parsed into readable text and were skipped: " + ", ".join(skipped_files))
if empty_entries:
    st.warning("Some submissions were empty after cleaning and were excluded from analysis: " + ", ".join(item["label"] for item in empty_entries))

if len(valid_assignments) < 2:
    st.info("Add at least two non-empty assignments to run the full integrity analysis.")
    st.stop()

document_features = analysis_results["document_features"]
pair_analysis = analysis_results["pair_analysis"]
cluster_summary = analysis_results["cluster_summary"]
enriched_assignments = analysis_results["enriched_assignments"]
metrics_frame = analysis_results["model_bundle"].metrics_frame.copy()

st.write("")
st.subheader("Cheating Alerts")
st.caption("Explainable pair-level findings with similarity, overlap, and model-based risk scoring.")

flagged_pairs = pair_analysis[pair_analysis["Risk Score"] >= similarity_threshold * 100]
if flagged_pairs.empty:
    st.success("No pairs crossed the current review threshold. Continue monitoring for softer overlap patterns.")
else:
    for _, row in flagged_pairs.head(6).iterrows():
        background = risk_color(float(row["Risk Score"]))
        st.markdown(
            f"""
            <div class="alert-box" style="background:{background};">
                <strong>{row["Pair"]}</strong><br/>
                Risk Score: {row["Risk Score"]:.1f}% | Similarity: {row["Similarity"]:.3f} | Overlap: {row["Word Overlap"]:.3f}<br/>
                {row["Reason"]}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(highlight_terms_html(row["Common Terms"]), unsafe_allow_html=True)

overview_tab, models_tab, clusters_tab, submissions_tab = st.tabs(["Similarity Intelligence", "Model Benchmark", "Clusters & Outliers", "Submission Review"])

with overview_tab:
    st.markdown("##### Similarity Matrix")
    st.caption("Cosine similarity across all cleaned submissions.")
    similarity_table = build_similarity_table(document_features["labels"], document_features["similarity_matrix"])
    heatmap_fig, heatmap_ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(similarity_table, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=heatmap_ax)
    heatmap_ax.set_xlabel("Assignments")
    heatmap_ax.set_ylabel("Assignments")
    st.pyplot(heatmap_fig, use_container_width=True)
    st.dataframe(similarity_table, use_container_width=True)

    st.markdown("##### Pairwise Risk Table")
    display_pairs = pair_analysis.copy()
    display_pairs["Similarity"] = display_pairs["Similarity"].map(lambda value: f"{value:.3f}")
    display_pairs["Word Overlap"] = display_pairs["Word Overlap"].map(lambda value: f"{value:.3f}")
    display_pairs["Risk Score"] = display_pairs["Risk Score"].map(lambda value: f"{value:.1f}%")
    display_pairs["Common Terms"] = display_pairs["Common Terms"].map(lambda terms: ", ".join(terms) if terms else "None")
    st.dataframe(display_pairs, use_container_width=True)

with models_tab:
    st.markdown("##### Supervised Model Performance")
    st.caption("Metrics come from synthetic labeled pair data that simulates copied and independent submissions.")
    metrics_long = metrics_frame.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=metrics_long, x="Metric", y="Score", hue="Model", palette="Set2", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    st.pyplot(fig, use_container_width=True)

    formatted_metrics = metrics_frame.copy()
    for metric_name in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        formatted_metrics[metric_name] = formatted_metrics[metric_name].map(format_percentage)
    st.dataframe(formatted_metrics, use_container_width=True)

with clusters_tab:
    st.markdown("##### Cluster Visualization")
    st.caption("Assignments with similar linguistic structure tend to group together.")
    scatter_frame = pd.DataFrame(enriched_assignments)
    scatter_fig, scatter_ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=scatter_frame, x="x", y="y", hue="cluster", style="outlier_flag", s=160, palette="Set1", ax=scatter_ax)
    for _, row in scatter_frame.iterrows():
        scatter_ax.text(row["x"] + 0.01, row["y"] + 0.01, row["label"], fontsize=9)
    scatter_ax.set_xlabel("Component 1")
    scatter_ax.set_ylabel("Component 2")
    st.pyplot(scatter_fig, use_container_width=True)

    left_cluster_col, right_cluster_col = st.columns(2)
    with left_cluster_col:
        st.markdown("##### Cluster Summary")
        st.dataframe(cluster_summary, use_container_width=True)
    with right_cluster_col:
        st.markdown("##### Outlier Review")
        outlier_frame = scatter_frame[scatter_frame["outlier_flag"] == -1][["label", "cluster"]]
        if outlier_frame.empty:
            st.success("Isolation Forest did not find unusual submission patterns in this batch.")
        else:
            st.error("Unusual submissions detected. Review these items for style or structure anomalies.")
            st.dataframe(outlier_frame, use_container_width=True)

with submissions_tab:
    st.markdown("##### Submission Diagnostics")
    for item in enriched_assignments:
        card_color = "#eefbf3" if item["outlier_flag"] == 1 else "#fff4e5"
        st.markdown(
            f"""
            <div class="info-card" style="background:{card_color}; margin-bottom:0.8rem;">
                <strong>{item["label"]}</strong><br/>
                Cluster: {item["cluster"]} | Outlier status: {"Normal" if item["outlier_flag"] == 1 else "Review"}<br/>
                Cleaned token count: {len(item["tokens"])}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.text_area(f"Original text preview: {item['label']}", value=item["original_text"], height=120, key=f"preview-{item['id']}")

st.write("")
st.caption("Operational note: this analyzer is designed for triage and review. Final academic integrity decisions should always include human verification.")
