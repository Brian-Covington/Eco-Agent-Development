"""
streamlitapp.py — Live chat demo UI for the ADA Travel AI / EcoTraveler agent.

This is purely a PRESENTATION layer for the Part A video demo. It reuses the
EcoTravelAgent defined in 02_agent_definition_local.py — no agent logic, tools,
or prompts are duplicated here, so your graded notebook stays the source of truth.

Run it:
    streamlit run streamlitapp.py
then open the URL it prints (usually http://localhost:8501).

Prereqs:
    pip install streamlit          # (plus the deps the scripts already use)
    A .env file in this folder with ANTHROPIC_API_KEY=...   (same one 02/03 use)
    Run 01_data_pipeline_local.py first so ./data/tables/*.parquet exist.

ONE REQUIRED EDIT in 02_agent_definition_local.py so importing it here does NOT
auto-run the DEMO blocks. Near the bottom, change:
        if not ANTHROPIC_API_KEY:
to:
        if __name__ != "__main__":
            pass  # imported (e.g. by streamlitapp.py) — skip the demo blocks
        elif not ANTHROPIC_API_KEY:
(leave the rest of that block unchanged).
"""

import io
import re
import importlib.util
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st

# The agent module's filename starts with a digit ("02_..."), which is not a
# valid Python identifier, so a normal `import` won't work. We load it from its
# file path with importlib instead.
AGENT_FILE = Path(__file__).parent / "02_agent_definition_local.py"


@st.cache_resource(show_spinner="Loading EcoTravel agent…")
def load_agent_module():
    spec = importlib.util.spec_from_file_location("agent_def", str(AGENT_FILE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource(show_spinner=False)
def get_agent():
    """One agent instance, reused across reruns so multi-turn memory persists."""
    return load_agent_module().EcoTravelAgent()


def parse_tool_calls(captured_stdout: str):
    """chat(verbose=True) prints lines like '  [tool] search_hotels({...})'."""
    return re.findall(r"\[tool\]\s*(\w+)\(", captured_stdout)


def render_tools(tools):
    if tools:
        label = "🔧 Tools called: " + ", ".join(dict.fromkeys(tools))  # dedupe, keep order
        with st.expander(label):
            st.write(
                "The agent invoked these tools in its ReAct loop to ground the "
                "answer in real data rather than guessing."
            )


# ── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ADA Travel AI — EcoTraveler",
    page_icon="🌍",
    layout="centered",
)
st.title("🌍 ADA Travel AI")
st.subheader("Tourism Surge & Sustainable Travel Agent")
st.caption(
    "Ask about low-crowd hotels, crowd scores, weather, Airbnb listings, "
    "or a full low-crowd itinerary."
)

mod = load_agent_module()
agent = get_agent()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Status")
    if getattr(mod, "ANTHROPIC_API_KEY", ""):
        st.success("ANTHROPIC_API_KEY loaded ✓")
    else:
        st.error("No ANTHROPIC_API_KEY found — add it to .env for live answers.")

    st.write(f"**Model:** `{mod.CLAUDE_MODEL}`")
    st.write(f"**Hotel rows loaded:** {len(mod._hotel_df):,}")
    if len(mod._hotel_df) == 0:
        st.warning("Tables empty — run 01_data_pipeline_local.py first.")

    st.divider()
    st.markdown(
        "**Try these demo cities** (return curated fixture data, so they work "
        "even without paid TripAdvisor/Amadeus keys):\n\n"
        "- Sedona, AZ\n- Savannah, GA\n- Asheville, NC"
    )
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        agent.memory.clear()
        st.session_state.messages = []
        st.rerun()

# ── Conversation history ─────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_tools(m.get("tools", []))

# ── Handle new input ─────────────────────────────────────────────────────────
placeholder = "e.g. Find low-crowd hotels near Sedona, AZ for a trip in October"
prompt = st.chat_input(placeholder=placeholder)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            buffer = io.StringIO()
            try:
                # Capture the verbose [tool] prints so we can surface them in the UI.
                with redirect_stdout(buffer):
                    reply = agent.chat(prompt, verbose=True)
                tools = parse_tool_calls(buffer.getvalue())
            except Exception as e:  # noqa: BLE001 — show any agent/API error in-app
                reply = (
                    f"⚠️ The agent hit an error: `{e}`\n\n"
                    "If this mentions authentication, check that ANTHROPIC_API_KEY "
                    "is set correctly in your .env file."
                )
                tools = []

        st.markdown(reply)
        render_tools(tools)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "tools": tools}
    )