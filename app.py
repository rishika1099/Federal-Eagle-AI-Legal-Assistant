# app.py
import os
import re
import time
from io import BytesIO
from pathlib import Path

# Must be set BEFORE importing crewai / crew
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

from dotenv import load_dotenv
import streamlit as st

def load_streamlit_secrets():
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:
        pass

# Load .env reliably even when Streamlit changes working dir
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

# Load Streamlit secrets into environment variables
load_streamlit_secrets()

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Page 
st.set_page_config(
    page_title="Federal Eagle 🦅",
    page_icon="⚖️",
    layout="wide",
)

st.title("Federal Eagle 🦅")
st.caption(
    "⚖️ U.S. Federal Legal Assistant powered by CrewAI."
)

# Defaults (no sidebar toggles) 
SHOW_FULL_STATUTE_TEXT = True

# Session State 
if "example" not in st.session_state:
    st.session_state.example = ""
if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None
if "last_input" not in st.session_state:
    st.session_state.last_input = ""

# Helpers 
def create_docx_from_text(content: str) -> BytesIO:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.1)
        section.right_margin = Inches(1.1)

    lines = str(content).split("\n")
    for line in lines:
        line = line.rstrip()
        if not line.strip():
            doc.add_paragraph()
            continue

        if line.strip().isupper() and len(line.strip()) >= 4:
            p = doc.add_paragraph(line.strip())
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.runs[0]
            run.bold = True
            run.font.size = Pt(12)
        else:
            p = doc.add_paragraph(line)
            if p.runs:
                p.runs[0].font.size = Pt(11)

    bio = BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio


def render_document_preview(text: str):
    lines = str(text).split("\n")
    out = []
    for ln in lines:
        s = ln.strip()
        esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if s.isupper() and len(s) >= 4:
            out.append(f"<div style='font-weight:700; margin-top:10px'>{esc}</div>")
        else:
            out.append(f"<div style='margin:2px 0'>{esc}</div>")

    html = "\n".join(out)

    st.markdown(
        f"""
        <div style="
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 14px;
            padding: 18px;
            background: rgba(255,255,255,0.03);
            line-height: 1.55;
            font-size: 15px;
        ">{html}</div>
        """,
        unsafe_allow_html=True,
    )


def normalize_filename(name: str) -> str:
    name = (name or "legal_document").strip().lower()
    name = re.sub(r"[^a-z0-9_-]+", "_", name)
    return name.strip("_") or "legal_document"


# Sidebar 
with st.sidebar:
    st.subheader("ℹ️ About this tool")
    st.write(
        "Describe a situation that may involve U.S. federal law. The app summarizes the issue, "
        "retrieves relevant U.S. Code (USC) sections from a local search index, optionally pulls "
        "federal precedents from trusted legal sources, and generates a practical draft document for "
        "internal use."
    )

    st.divider()
    st.subheader("📋 Example Cases")

    examples = {
        "🖥️ Computer Fraud": (
            "An employee accessed company databases using stolen credentials and "
            "downloaded proprietary customer data. They transmitted this data via "
            "email to a competitor in another state."
        ),
        "💰 Wire Fraud": (
            "A person created a fake investment website and sent promotional emails "
            "to potential investors across multiple states, promising guaranteed returns."
        ),
        "💳 Identity Theft": (
            "Someone used my stolen Social Security number to open credit card accounts "
            "and made fraudulent purchases across several states."
        ),
        "🚨 Bank Robbery": (
            "Two individuals entered a federally-insured bank with firearms and stole cash. "
            "They fled across state lines and were apprehended later."
        ),
        "🏦 Bank Fraud": (
            "False information was submitted to a federally insured bank to obtain loans "
            "and lines of credit, resulting in financial losses."
        ),
        "💊 Drug Trafficking": (
            "An individual was caught transporting controlled substances across state lines "
            "using interstate highways."
        ),
        "💸 Tax Evasion": (
            "A business owner failed to report income and created false records to "
            "claim fraudulent deductions over several years."
        ),
        "💵 Money Laundering": (
            "Funds from suspected unlawful activity were moved through multiple accounts "
            "and structured transactions to conceal their source."
        ),
        "📨 Mail Fraud": (
            "A person mailed deceptive documents to victims to induce payments for services "
            "that were never provided."
        ),
        "🔐 Internal Data Breach": (
            "A company discovered unauthorized access to internal systems and is conducting an "
            "internal review for compliance, reporting obligations, and containment."
        ),
        "🌱 Environmental Violation": (
            "A company discharged pollutants into a waterway and may have violated federal "
            "environmental regulations."
        ),
        "📑 Federal Contract Fraud": (
            "A contractor submitted inflated invoices and false certifications on a federal "
            "government contract."
        ),
        "🧑‍💼 Workplace Harassment": (
            "An employee at a federal contractor reports harassment and retaliation after making "
            "an internal complaint, and wants to document the facts and options."
        ),
    }

    for label, text in examples.items():
        if st.button(label, use_container_width=True):
            st.session_state.example = text

# Input 
default_text = st.session_state.get("example", "") or st.session_state.get("last_input", "")

# Public-use safety controls (kill switch, mandatory disclaimer, rate limit)
from tools import jobs
from tools.usc_sections_search_tool import get_section
from tools.reliability import is_enabled, disabled_message, SessionRateLimiter
from tools.safety import check_input
from tools.observability import new_run, get_logger

if "session_id" not in st.session_state:
    import uuid
    st.session_state.session_id = uuid.uuid4().hex
if "_rate_limiter" not in st.session_state:
    st.session_state._rate_limiter = SessionRateLimiter()

if not is_enabled():
    st.error(f"🛑 {disabled_message()}")
    st.stop()

# Mandatory disclaimer acknowledgement (a public legal tool needs this)
st.markdown(
    "> ⚠️ **Educational tool only.** Federal Eagle does not provide legal advice. "
    "If you face a real legal matter, please consult a licensed attorney in your jurisdiction."
)
ack = st.checkbox(
    "I understand this is an educational tool, not legal advice, and I will consult a lawyer for real matters.",
    value=False,
    key="disclaimer_ack",
)

with st.form("legal_form"):
    user_input = st.text_area(
        "📝 Describe your federal legal issue:",
        value=default_text,
        height=190,
        placeholder="What happened? Who was involved? Where/when? Any interstate or federal elements?",
    )
    want_precedents = st.checkbox(
        "Include court precedents (searches saved court opinions and trusted legal sites)", value=True,
        help="Turn this off for a cheaper answer based on the statutes alone.",
    )
    submitted = st.form_submit_button("🔍 Analyze Case", use_container_width=True)

# Run analysis ONLY on submit
if submitted:
    if not ack:
        st.warning("⚠️ Please acknowledge the educational-use disclaimer above before submitting.")
        st.stop()
    if not user_input.strip():
        st.warning("⚠️ Please enter a legal issue to analyze.")
    else:
        # Rate limit per session
        allowed, remaining, retry_after = st.session_state._rate_limiter.check(st.session_state.session_id)
        if not allowed:
            st.error(
                f"🛑 Rate limit reached. You can submit another analysis in about {retry_after} seconds."
            )
            st.stop()

        # Allocate a fresh run_id and logger for this analysis
        run_id = new_run(label=f"app_{st.session_state.session_id[:8]}")
        log = get_logger(run_id)
        log("request.received", payload={
            "session_id": st.session_state.session_id,
            "input_chars": len(user_input),
            "remaining_quota": remaining,
        })

        # Safety gates BEFORE we spend a single token
        decision = check_input(user_input)
        log("safety.decision", payload=decision.as_log_payload())
        if not decision.allowed:
            st.error(
                f"🛑 Federal Eagle cannot analyze that input.\n\n**Reason:** {decision.reason}\n\n"
                "If you are in immediate danger, please contact local authorities. "
                "For mental health support in the U.S., dial 988."
            )
            st.stop()
        clean_input = decision.sanitized_input or user_input
        if decision.category == "injection_redacted":
            st.info("ℹ️ Detected and redacted prompt-injection patterns in your input.")

        st.session_state.example = ""
        st.session_state.last_input = user_input
        st.session_state.last_run_id = run_id

        st.session_state.analysis_data = None
        st.session_state.job_id = jobs.submit(clean_input, want_precedents, run_id)

# Follow the running job. The work happens in a separate process (tools/jobs.py), so it carries on
# when this page reruns, and a crashed worker is replaced and continues from the last finished stage.
STAGES = {
    "intake": "Understood the facts",
    "usc": "Searched the U.S. Code",
    "precedent": "Looked for court precedents",
    "analysis_draft": "Compared the facts with each statute",
    "document": "Drafted the document",
    "analysis": "Checked every explanation against the statute text",
}
if st.session_state.get("job_id"):
    with st.status("Analyzing. This usually takes under a minute…", expanded=True) as box:
        shown, last_check = set(), time.time()
        while True:
            job = jobs.status(st.session_state.job_id)
            if job is None or job["status"] in ("done", "failed"):
                break
            if job["status"] == "queued" and job["ahead"]:
                box.update(label=f"Waiting: {job['ahead']} analysis(es) ahead of yours…")
            elif job["status"] == "running":
                box.update(label="Analyzing. This usually takes under a minute…")
            for name, label in STAGES.items():
                if name in job["stages"] and name not in shown:
                    shown.add(name)
                    st.write(f"✅ {label}")
            if time.time() - last_check > 10:  # replace the worker if it has died
                jobs.ensure_workers()
                last_check = time.time()
            time.sleep(0.5)
        st.session_state.job_id = None
        if job and job["status"] == "done":
            st.session_state.analysis_data = job["stages"]["report"]
            box.update(label="Analysis complete", state="complete", expanded=False)
        else:
            box.update(label="The analysis did not finish", state="error")
            st.error((job or {}).get("error") or "This analysis is no longer available. Please submit it again.")


# Render from persisted state (survives download reruns) 
data = st.session_state.analysis_data
if data:
    disclaimer = (data.get("disclaimer") or "").strip()
    if disclaimer:
        if not disclaimer.lstrip().startswith("⚠️"):
            disclaimer = f"⚠️ {disclaimer}"
        st.info(disclaimer)

    st.divider()

    tab_names = ["🔍 Summary", "📚 Statutes (USC DB)", "🧩 Elements", "🏛️ Precedents", "📄 Draft"]
    tabs = st.tabs(tab_names)

    # Summary 
    with tabs[0]:
        summary = data.get("summary", {}) or {}
        st.subheader(summary.get("primary_issue", "Case Summary"))

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Case Type", summary.get("case_type", "unclear"))
        with col2:
            st.metric("Confidence", summary.get("confidence", "medium"))
        with col3:
            hooks = summary.get("federal_hook", [])
            st.metric("Federal Hooks", str(len(hooks)) if isinstance(hooks, list) else "n/a")

        not_federal = summary.get("federal_basis") == "none_apparent"
        if hooks:
            st.markdown("**What could make it federal:**" if not_federal else "**Why this may be federal:**")
            for h in hooks:
                st.write(f"- {h}")
        if not_federal:
            st.warning(
                "Nothing in this description clearly points to a federal matter. State or local law may apply "
                "instead. Treat the statutes below as background, not as a match."
            )

        assumptions = summary.get("assumptions", [])
        if assumptions:
            with st.expander("Assumptions used", expanded=False):
                for a in assumptions:
                    st.write(f"- {a}")

        questions = data.get("clarifying_questions", [])
        if questions:
            st.markdown("**Clarifying questions (to improve accuracy):**")
            for q in questions:
                st.write(f"- {q}")

        next_steps = data.get("next_steps", [])
        if next_steps:
            st.markdown("**Practical next steps:**")
            for s in next_steps:
                st.write(f"- {s}")

    # Statutes 
    with tabs[1]:
        statutes = data.get("statutes", []) or []
        if not statutes:
            st.warning("No statutes returned.")
        else:
            rows = []
            for s in statutes:
                rows.append(
                    {
                        "Citation": s.get("citation", ""),
                        "Fit": s.get("fit", ""),
                        "Section": s.get("section_title", ""),
                        "Title": s.get("title", ""),
                        "Why relevant": s.get("why_relevant", ""),
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

            for s in statutes:
                citation = s.get("citation", "USC")
                title_name = s.get("title_name", "")
                section_title = s.get("section_title", "")

                label = f"{citation}: {section_title}" if section_title else citation
                if title_name:
                    label += f" ({title_name})"

                check = s.get("claim_check") or {}
                source = get_section(citation)
                with st.expander(label if check.get("status") == "verified" else f"⚠️ {label}"):
                    st.markdown(f"**Why it may be relevant ({s.get('fit', 'possible')} fit):** {s.get('why_relevant', '')}")
                    if check.get("status") == "verified":
                        st.caption("✅ Checked: the quotes behind this explanation were found word for word in the statute or your description.")
                    else:
                        st.warning(
                            "This explanation could not be fully checked against the statute text. "
                            "Compare it with the official text below before relying on it."
                        )
                    quotes = [c for c in check.get("claims") or [] if c.get("found")]
                    if quotes:
                        with st.popover("Show the quotes"):
                            for c in quotes:
                                where = citation if c.get("source") == "statute" else "Your description"
                                st.markdown(f"{c.get('claim', '')}")
                                st.caption(f"{where}: “{c.get('quote', '')}”")

                    elems = s.get("elements", [])
                    if elems:
                        st.markdown("**High-level elements (summary):**")
                        for e in elems:
                            st.write(f"- {e}")

                    excerpt = (s.get("excerpt") or "").strip()
                    if excerpt:
                        st.markdown("**Excerpt (retrieved from USC text):**")
                        st.code(excerpt, language="text", wrap_lines=True)

                    if source and SHOW_FULL_STATUTE_TEXT:
                        st.markdown("**Official statute text (first 6,000 characters):**")
                        st.code(source["text"][:6000], language="text", wrap_lines=True)

    # Elements 
    with tabs[2]:
        elements_analysis = data.get("elements_analysis", []) or []
        if not elements_analysis:
            st.warning("No elements analysis returned.")
        else:
            for item in elements_analysis:
                citation = item.get("citation", "Statute")
                with st.expander(f"{citation}", expanded=True):
                    checklist = item.get("checklist", []) or []
                    if not checklist:
                        st.write("No checklist items.")
                        continue

                    for idx, c in enumerate(checklist):
                        status = c.get("status", "unknown")
                        icon = "✅" if status == "met" else ("❓" if status == "unknown" else "⚠️")
                        st.markdown(f"{icon} **{c.get('element', '')}**  \nStatus: `{status}`")

                        facts = c.get("supporting_facts", []) or []
                        for f in facts:
                            st.write(f"- {f}")

                        if idx != len(checklist) - 1:
                            st.divider()

    # Precedents 
    with tabs[3]:
        precedents = data.get("precedents", []) or []
        notes = data.get("precedent_notes", None)
        if notes is None:
            notes = data.get("notes", [])
        if not isinstance(notes, list):
            notes = [str(notes)]

        if not precedents:
            st.warning("No precedents returned.")
            if notes:
                st.caption("Notes:")
                for n in notes:
                    if str(n).strip():
                        st.write(f"- {n}")
        else:
            if notes:
                with st.expander("Notes", expanded=False):
                    for n in notes:
                        if str(n).strip():
                            st.write(f"- {n}")

            for p in precedents:
                name = p.get("name", "Case")
                court_year = p.get("court_year", "")
                header = f"{name} ({court_year})" if court_year else name
                header += {"direct": " | same legal question", "similar": " | similar conduct"}.get(p.get("fit"), "")

                with st.expander(header):
                    holding = (p.get("holding") or "").strip()
                    relevance = (p.get("relevance") or "").strip()
                    url = (p.get("url") or "").strip()

                    if holding:
                        st.markdown(f"**Holding:** {holding}")
                    if p.get("quote"):
                        st.caption("In the court's words (found word for word in the opinion):")
                        st.text(p["quote"])
                    if relevance:
                        st.markdown(f"**Relevance:** {relevance}")
                    if p.get("citation"):
                        st.caption(f"Citation: {p['citation']}")
                    if url:
                        st.link_button("Read the opinion", url, use_container_width=True)

    # Draft 
    with tabs[4]:
        draft = data.get("draft_document", {}) or {}
        doc_type = draft.get("document_type", "Draft Document")
        content = (draft.get("content") or "").strip()

        st.subheader(doc_type)

        if not content:
            st.warning("No drafted document content returned.")
        else:
            render_document_preview(content)
            
            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

            safe_name = normalize_filename(doc_type)

            col1, col2 = st.columns(2)
            with col1:
                bio = create_docx_from_text(content)
                st.download_button(
                    "📄 Download Word (.docx)",
                    data=bio,
                    file_name=f"{safe_name}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            with col2:
                st.download_button(
                    "📝 Download Text (.txt)",
                    content,
                    file_name=f"{safe_name}.txt",
                    use_container_width=True,
                )
