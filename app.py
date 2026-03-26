import streamlit as st
import nltk
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pdfminer.high_level import extract_text

# ----------------------------
# SETUP
# ----------------------------
st.set_page_config(page_title="AI Resume Screener", layout="centered")

nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# Load BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# ----------------------------
# TEXT PREPROCESSING
# ----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ----------------------------
# EXTRACT TEXT FROM PDF
# ----------------------------
def extract_resume(file):
    return extract_text(file)

# ----------------------------
# SKILL DATABASE
# ----------------------------
skills_db = [
    "python", "java", "c", "c++",
    "machine learning", "deep learning", "nlp",
    "sql", "mongodb",
    "html", "css", "javascript", "react", "nodejs",
    "rest api", "data structures", "oop",
    "tf-idf", "cosine similarity", "scikit-learn",
    "flask", "data analysis"
]

def extract_skills(text):
    found = []
    for skill in skills_db:
        if skill in text:
            found.append(skill)
    return found

# ----------------------------
# SKILL MATCH SCORE
# ----------------------------
def skill_match_score(resume_skills, jd_skills):
    if not jd_skills:
        return 0
    match = len(set(resume_skills) & set(jd_skills))
    return (match / len(jd_skills)) * 100

# ----------------------------
# UI
# ----------------------------
st.markdown("""
    <h1 style='text-align: center; color: #4CAF50;'>🤖 AI Resume Screening System (BERT Powered)</h1>
    <p style='text-align: center;'>Upload your resume and compare with job description</p>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_desc = st.text_area("🧾 Paste Job Description")

# ----------------------------
# MAIN LOGIC
# ----------------------------
if uploaded_file and job_desc:

    resume_text = extract_resume(uploaded_file)

    clean_resume = preprocess(resume_text)
    clean_jd = preprocess(job_desc)

    # ----------------------------
    # BERT EMBEDDINGS
    # ----------------------------
    embeddings = model.encode([clean_resume, clean_jd])

    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    match_score = round(similarity * 100, 2)

    # ----------------------------
    # SKILL MATCHING
    # ----------------------------
    resume_skills = extract_skills(clean_resume)
    jd_skills = extract_skills(clean_jd)

    missing_skills = list(set(jd_skills) - set(resume_skills))

    skill_score = skill_match_score(resume_skills, jd_skills)

    # ----------------------------
    # FINAL HYBRID SCORE
    # ----------------------------
    final_score = round((0.7 * match_score) + (0.3 * skill_score), 2)

    # ----------------------------
    # OUTPUT
    # ----------------------------
    st.subheader("📊 Final Match Score")
    st.progress(int(final_score))
    st.write(f"{final_score}%")

    st.subheader("📌 Detailed Analysis")
    st.write(f"Semantic Similarity (BERT): {match_score}%")
    st.write(f"Skill Match Score: {round(skill_score,2)}%")

    st.subheader("🧠 Skill Analysis")
    st.write("✅ Matched Skills:", list(set(resume_skills) & set(jd_skills)))
    st.write("❌ Missing Skills:", missing_skills)

    # Suggestions
    if missing_skills:
        st.subheader("💡 Suggestions to Improve")
        for skill in missing_skills:
            st.write(f"👉 Learn {skill}")

    # HR Feedback
    st.subheader("💼 HR Feedback")

    if final_score > 80:
        st.success("🔥 Strong candidate. Highly recommended.")
    elif final_score > 60:
        st.warning("⚠️ Good candidate. Can improve some skills.")
    else:
        st.error("❌ Not a strong match. Needs improvement.")

    # Resume Preview
    with st.expander("📄 View Extracted Resume Text"):
        st.write(resume_text[:1000])