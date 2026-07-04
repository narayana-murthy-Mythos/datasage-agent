import os

import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import agent
from sample_data import generate_orders

load_dotenv()

st.set_page_config(page_title="DataSage", layout="wide")

st.title("DataSage")
st.caption(
    f"An autonomous AI data analyst - powered by {agent.MODEL}. "
    "Ask a question; the agent writes and runs Python until it finds the answer."
)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.header("Setup")
    if os.getenv("ANTHROPIC_API_KEY"):
        st.success("Anthropic API key loaded")
    else:
        st.error("ANTHROPIC_API_KEY missing - copy .env.example to .env and add your key")

    st.header("Data")
    uploaded = st.file_uploader("Upload any CSV", type="csv")
    if uploaded is not None:
        st.session_state.df = pd.read_csv(uploaded)
        st.session_state.turns = []

    if st.button("Use sample data (e-commerce orders)"):
        st.session_state.df = generate_orders()
        st.session_state.turns = []

    if "df" in st.session_state:
        st.write(f"{st.session_state.df.shape[0]} rows x {st.session_state.df.shape[1]} columns")

if "df" not in st.session_state:
    st.info("Upload a CSV or load the sample data to begin.")
    st.stop()

df: pd.DataFrame = st.session_state.df
client = anthropic.Anthropic()

with st.expander("Preview data"):
    st.dataframe(df.head(50), use_container_width=True)

if "turns" not in st.session_state:
    st.session_state.turns = []

# -------------------------------------------------
# Replay previous turns
# -------------------------------------------------
for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        for step in turn["steps"]:
            kind, payload = step
            if kind == "thought":
                st.markdown(payload)
            elif kind == "code":
                with st.expander("Ran code", expanded=False):
                    st.code(payload, language="python")
            elif kind == "result":
                output, figures, is_error = payload
                with st.expander("Output" + (" (error)" if is_error else ""), expanded=False):
                    st.code(output)
                for fig in figures:
                    st.pyplot(fig)
        st.markdown(turn["answer"])

# -------------------------------------------------
# New question
# -------------------------------------------------
if question := st.chat_input("e.g. Which product category drives the most revenue, and is it growing?"):
    with st.chat_message("user"):
        st.markdown(question)

    # prior turns as plain text so the agent has conversational context
    history = []
    for turn in st.session_state.turns:
        history.append({"role": "user", "content": turn["question"]})
        history.append({"role": "assistant", "content": turn["answer"]})

    steps, answer = [], ""
    with st.chat_message("assistant"):
        try:
            with st.status("Agent working...", expanded=True) as status:
                for kind, payload in agent.run_agent(client, df, question, history):
                    if kind == "thought":
                        st.markdown(payload)
                        steps.append((kind, payload))
                    elif kind == "code":
                        st.code(payload, language="python")
                        steps.append((kind, payload))
                    elif kind == "result":
                        output, figures, is_error = payload
                        st.code(output)
                        steps.append((kind, payload))
                    elif kind == "answer":
                        answer = payload
                        status.update(label="Done", state="complete", expanded=False)
            # figures + answer rendered outside the status box for visibility
            for kind, payload in steps:
                if kind == "result":
                    for fig in payload[1]:
                        st.pyplot(fig)
            st.markdown(answer)
        except anthropic.AuthenticationError:
            st.error("Invalid API key - check your .env file.")
        except anthropic.RateLimitError:
            st.error("Rate limited - wait a moment and retry.")
        except anthropic.APIStatusError as e:
            st.error(f"API error ({e.status_code}): {e.message}")

    if answer:
        st.session_state.turns.append(
            {"question": question, "steps": steps, "answer": answer}
        )
