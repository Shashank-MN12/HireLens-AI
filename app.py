"""Streamlit interface for the HireLens AI prototype."""

from __future__ import annotations

import json

import streamlit as st

from src.predictor import predict


st.set_page_config(page_title="HireLens AI", page_icon="🔎", layout="wide")
st.title("HireLens AI")
st.caption("Evidence-aware resume and job-description analysis")
st.info(
    "Prototype for learning and decision support. The model was trained on simulated labels; "
    "it does not predict hiring outcomes and must not make hiring decisions."
)

with st.sidebar:
    st.header("Resume input")
    input_mode = st.radio("Choose a resume source", ["Paste text", "Upload PDF"])
    resume_text = ""
    if input_mode == "Paste text":
        resume_text = st.text_area("Resume text", height=250, key="resume_text")
    else:
        uploaded = st.file_uploader("Resume PDF", type=["pdf"], help="Maximum size: 10 MB.")
        if uploaded is not None:
            if uploaded.size > 10 * 1024 * 1024:
                st.error("This PDF is larger than 10 MB.")
            else:
                try:
                    import fitz
                    document = fitz.open(stream=uploaded.getvalue(), filetype="pdf")
                    if document.is_encrypted:
                        st.error("This PDF is password-protected. Paste its text instead.")
                    elif len(document) > 50:
                        st.error("This PDF has more than 50 pages. Paste the relevant text instead.")
                    else:
                        resume_text = "\n".join(page.get_text("text") for page in document).strip()
                        if resume_text:
                            st.success(f"Read text from {len(document)} page(s).")
                        else:
                            st.warning("No selectable text was found. This may be a scanned PDF; paste its text instead.")
                except ImportError:
                    st.error("PDF reading needs PyMuPDF. Install project dependencies or paste resume text.")
                except Exception as exc:
                    st.error(f"Could not read this PDF: {exc}")

job_text = st.text_area("Job description", height=220, placeholder="Paste the full job description, including required and preferred criteria.")
run = st.button("Analyze suitability", type="primary", use_container_width=True)

if run:
    try:
        result = predict(resume_text, job_text)
        left, right = st.columns([1, 2])
        with left:
            st.metric("Matching score", f"{result['matching_score']:.1f} / 100")
            st.subheader(result["suitability"])
            st.caption(
                f"Uncalibrated confidence proxy: {result['confidence']:.2f} "
                f"({result['confidence_method']}; not a success probability)"
            )
        with right:
            st.subheader("Explanation")
            for line in result["prediction_explanation"]:
                st.write(f"- {line}")

        st.subheader("Skill evidence")
        st.write("Matched skills")
        if result["matched_skills"]:
            st.dataframe(result["matched_skills"], use_container_width=True, hide_index=True)
        else:
            st.write("No catalog skills were found with supporting resume text.")
        st.write("Missing mandatory requirements")
        if result["missing_mandatory_requirements"]:
            st.dataframe(result["missing_mandatory_requirements"], use_container_width=True, hide_index=True)
        else:
            st.write("None detected.")
        st.write("Missing preferred requirements")
        st.write(", ".join(result["missing_preferred_requirements"]) or "None detected.")
        if result["unseen_job_skills"]:
            st.write("Unrecognized job terms:", ", ".join(result["unseen_job_skills"]))
        if result["related_skill_signals"]:
            st.write("Related skill signals (not exact matches):")
            st.dataframe(result["related_skill_signals"], use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Experience")
            st.json(result["experience_assessment"])
        with col2:
            st.subheader("Qualifications")
            st.json(result["qualification_assessment"])
        st.subheader("Reliability notes")
        for warning in result["warnings"]:
            st.warning(warning)
        with st.expander("View JSON output"):
            st.code(json.dumps(result, indent=2, ensure_ascii=False), language="json")
    except (ValueError, TypeError, FileNotFoundError) as exc:
        st.error(str(exc))
