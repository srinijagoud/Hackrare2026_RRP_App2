import streamlit as st
import pandas as pd
import requests
import time
from google import genai
#from google.api_core import exceptions
from pyhpo import Ontology, HPOSet


st.logo(image="images/streamlit-logo-primary-colormark-lighttext.png",
        icon_image="images/streamlit-mark-color.png")

if 'ontology_loaded' not in st.session_state:
    with st.spinner("Loading Medical Ontology..."):
        _ = Ontology()
    st.session_state.ontology_loaded = True

API_KEY = "<GEMINI API key>"
client = genai.Client(api_key=API_KEY)

@st.cache_data
def load_data():
    """ RRP patient dataset."""
    try:
        return pd.read_csv("patientdata.csv")
    except FileNotFoundError:
        # Fallback empty dataframe if file is missing during first run
        return pd.DataFrame(columns=["Age", "Gender", "Symptoms", "Response to Medical Treatment"])

def get_hpo_suggestions(query):
    """Fetches standardized terms from NIH."""
    if not query or len(query) < 3: return []
    url = f"https://clinicaltables.nlm.nih.gov/api/hpo/v3/search?terms={query}&df=id,name"
    res = requests.get(url)
    return res.json()[3] if res.status_code == 200 else []


def call_gemini_safe(prompt):
    """Gemini call with exponential backoff to handle 429 errors."""
    for delay in [1, 3, 7]:
        try:
            return client.models.generate_content(
                model="gemini-1.5-flash",  # Flash has higher RPM for solo hackers
                contents=prompt
            )
        except Exception as e:
            if "429" in str(e):
                time.sleep(delay)
                continue
            return f"Error: {str(e)}"
    return "Quota limit reached. Please wait 60 seconds."

def calculate_criticality(surgeries, isi, age):
    """Calculates a custom Criticality Index (0-100)"""
    # High surgery count + low interval + young age = High Criticality
    # Score = (Surgeries * 2) + (12 - ISI) + (1 if age < 10 else 0)
    base_score = (surgeries * 1.5) + (12 - isi)
    if age < 12: base_score += 10 # Pediatric cases are higher risk
    return min(int(base_score), 100)

st.set_page_config(page_title="RRP Precision Engine", layout="wide")
df = load_data()

with st.sidebar:
    use_mock = st.toggle("Mock Mode", value=True)
if st.button("Predict"):
    if use_mock:
        st.write("Mocking...")

with st.sidebar:
    st.header("Patient Vitals")
    age = st.number_input("Age", 0, 100, 25)
    hpv = st.selectbox("HPV Subtype", ["11", "6", "Unknown"])
    surgeries = st.number_input("Lifetime Surgeries", 0, 100, 15)
    isi = st.slider("ISI (Months)", 1, 12, 2)
crit_score = calculate_criticality(surgeries, isi, age)

if crit_score > 60:
    label, color, desc = "🔴 CRITICAL", "normal", "High risk of airway compromise."
elif crit_score > 30:
    label, color, desc = "🟡 URGENT", "off", "Moderate regrowth; monitor closely."
else:
    label, color, desc = "🟢 STABLE", "inverse", "Manageable surgical interval."

st.title("RRP Predictive Decision Support")

c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    st.metric("Criticality Index", f"{crit_score}/100")
with c2:
    st.subheader(label)
with c3:
    st.info(desc)

st.divider()

st.title("Rare Disease Therapeutic Matcher (RRP)")
#st.title(":blue[Rare Disease Therapeutic Matcher (RRP)")
df = load_data()
st.subheader("🔍 Symptom Entry (HPO)")
symptom_query = st.text_input("Search symptoms (e.g., 'Stridor', 'Dyspnea')")
suggestions = get_hpo_suggestions(symptom_query)
selected = st.multiselect("Select Confirmed Symptoms", [f"{s[0]}|{s[1]}" for s in suggestions])

if st.button("🚀 Generate Personalized Ranking", type="primary"):
    if not selected:
        st.warning("Please select at least one HPO symptom to proceed.")
    else:
        user_hpo_ids = [s.split("|")[0] for s in selected]
        user_set = HPOSet.from_queries(user_hpo_ids)
        def calc_sim(row_hpo):
            try:
                target_set = HPOSet.from_queries(str(row_hpo).split(';'))
                return user_set.similarity(target_set)
            except:
                return 0
        df['similarity'] = df['Symptoms'].apply(calc_sim)
        best_match = df.sort_values('similarity', ascending=False).iloc[0]

        if use_mock:
            time.sleep(1)  # Visual feedback
            st.subheader("📋 Predicted Rankings (Simulated)")
            st.markdown("""
            1. **Papzimeos** (Good Response) - *Recommended for high surgery frequency.*
            2. **INO-3107** (Fair Response) - *Investigational match for HPV-11.*
            3. **Bevacizumab** (Poor Response) - *Lower priority for laryngeal-only cases.*
            """)
        else:
            with st.spinner("Gemini 3.1 Flash is analyzing clinical data..."):
                prompt = f"""
                Identify therapy ranking for RRP patient.
                DATASET MATCH: Similarity {best_match['similarity']:.2f}, Prev Outcome: {best_match['Response to Medical Treatment']}
                PATIENT: Age {age}, HPV-{hpv}, {surgeries} surgeries, ISI {isi}mo. HPO: {selected}.
                Rank 2026 options: Papzimeos, Bevacizumab, INO-3107. 
                Include: Status, Predictive Response, and Plausible Mechanism.
                """
                response = call_gemini_safe(prompt)
                st.subheader("📋 Predicted Rankings (AI Generated)")
                st.markdown(response.text if hasattr(response, 'text') else response)

        with st.expander("📊 View Dataset Evidence"):
            #st.write(f"Match Confidence: *{best_match['similarity']:.12%}**")
            st.write(f"Match Confidence: **{best_match['similarity']:.2%}**")
            st.dataframe(pd.DataFrame([best_match]).drop(columns=['similarity']))

st.divider()
st.caption("Harvard Hackathon MVP | RRP Clinical Decision Support v2026")