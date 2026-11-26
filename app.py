"""Gen-BI Financial Analytics Dashboard (Streamlit).

1. Categorises bank-statement transactions with sentence embeddings + logistic regression.
2. Shows a dashboard and a ledger with the model's confidence per row.
3. Lets you ask questions in plain English: a LangChain pandas agent writes and
   runs pandas code, and every answer shows the code it ran.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from model import EMBEDDING_MODEL, build_embedding_pipeline, predict_with_confidence

DATA = Path(__file__).parent / "data"
REQUIRED_COLUMNS = ["Date", "Transaction Details", "Amount"]
REVIEW_THRESHOLD = 0.6  # rows below this confidence are flagged for review
HISTORY_TURNS = 3       # previous Q&A pairs passed to the agent as context

AGENT_PREFIX = """You are working with a pandas DataFrame named `df` that holds one person's bank transactions.
Columns:
- Date (datetime64): transaction date
- Description (str): raw bank description
- Amount (float): signed amount. Negative = money out, positive = money in.
- Direction (str): "Out" or "In"
- Category (str): predicted category, one of: {categories}
- Confidence (float 0-1): classifier confidence for Category

Rules:
- Always compute answers by running pandas code. Never estimate numbers.
- For spending questions use rows where Direction == "Out" and report amounts as positive numbers.
- If a question is ambiguous (for example "last month" or a category that does not exist), state the
  assumption you made in your answer.
- The data covers {start} to {end}. If asked about dates outside that range, say there is no data.
"""


@st.cache_resource(show_spinner="Loading embedding model and training classifier...")
def load_classifier():
    labelled = pd.read_csv(DATA / "transactions_labeled.csv")
    label_encoder = LabelEncoder().fit(labelled["category"])
    pipeline = build_embedding_pipeline()
    pipeline.fit(labelled["description"], label_encoder.transform(labelled["category"]))
    return pipeline, label_encoder


def load_metrics():
    path = DATA / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def prepare(raw: pd.DataFrame, pipeline, label_encoder):
    """Validate the statement, categorise it and work out money in/out."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        return None, f"The file is missing these columns: {', '.join(missing)}."

    df = pd.DataFrame({
        "Date": pd.to_datetime(raw["Date"], errors="coerce"),
        "Description": raw["Transaction Details"].astype(str),
        "Amount": pd.to_numeric(raw["Amount"], errors="coerce"),
    })
    bad = df["Date"].isna() | df["Amount"].isna()
    note = f"Skipped {int(bad.sum())} row(s) with an unreadable date or amount." if bad.any() else None
    df = df[~bad].sort_values("Date").reset_index(drop=True)
    if df.empty:
        return None, "No usable rows found."

    df["Category"], df["Confidence"] = predict_with_confidence(pipeline, label_encoder, df["Description"])

    if (df["Amount"] < 0).any():
        df["Direction"] = df["Amount"].map(lambda a: "In" if a > 0 else "Out")
    else:
        # All amounts positive: the file has no sign convention, so fall back on the category.
        df["Direction"] = df["Category"].map(lambda c: "In" if c == "Income" else "Out")
        df["Amount"] = df["Amount"].where(df["Direction"] == "In", -df["Amount"])
        extra = "All amounts were positive, so money in/out was inferred from the predicted category."
        note = f"{note} {extra}" if note else extra
    return df, note


def render_dashboard(df: pd.DataFrame):
    money_in = df.loc[df["Direction"] == "In", "Amount"].sum()
    money_out = -df.loc[df["Direction"] == "Out", "Amount"].sum()
    flagged = int((df["Confidence"] < REVIEW_THRESHOLD).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Money in", f"${money_in:,.2f}")
    c2.metric("Money out", f"${money_out:,.2f}")
    c3.metric("Net", f"${money_in - money_out:,.2f}")
    c4.metric("Rows to review", flagged, help=f"Category confidence below {REVIEW_THRESHOLD:.0%}")

    spend = df[df["Direction"] == "Out"].assign(Spend=lambda d: -d["Amount"])
    if spend.empty:
        st.info("No outgoing transactions to chart.")
        return
    left, right = st.columns(2)
    with left:
        by_cat = spend.groupby("Category", as_index=False)["Spend"].sum().sort_values("Spend")
        st.plotly_chart(px.bar(by_cat, x="Spend", y="Category", orientation="h",
                               title="Spending by category"), use_container_width=True)
    with right:
        daily = spend.groupby("Date", as_index=False)["Spend"].sum()
        st.plotly_chart(px.line(daily, x="Date", y="Spend", markers=True,
                                title="Daily spending"), use_container_width=True)


def render_ledger(df: pd.DataFrame):
    st.caption(f"Rows with confidence below {REVIEW_THRESHOLD:.0%} are marked for review.")
    view = df.assign(Review=df["Confidence"] < REVIEW_THRESHOLD)
    st.dataframe(
        view[["Date", "Description", "Amount", "Category", "Confidence", "Review"]],
        use_container_width=True, hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )


def build_agent(df: pd.DataFrame, api_key: str, model_name: str, categories):
    from langchain_experimental.agents import create_pandas_dataframe_agent
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(api_key=api_key, model=model_name, temperature=0)
    prefix = AGENT_PREFIX.format(categories=", ".join(categories),
                                 start=df["Date"].min().date(), end=df["Date"].max().date())
    return create_pandas_dataframe_agent(
        llm, df.copy(),  # the agent gets a copy, so it cannot change the app's data
        agent_type="tool-calling", prefix=prefix,
        return_intermediate_steps=True, max_iterations=8,
        allow_dangerous_code=True,  # required by LangChain: the agent executes Python it writes
    )


def extract_steps(result):
    steps = []
    for action, observation in result.get("intermediate_steps", []):
        tool_input = getattr(action, "tool_input", "")
        code = tool_input.get("query", str(tool_input)) if isinstance(tool_input, dict) else str(tool_input)
        steps.append({"code": code, "output": str(observation)[:2000]})
    return steps


def with_history(question: str, messages) -> str:
    pairs = [(messages[i]["content"], messages[i + 1]["content"])
             for i in range(0, len(messages) - 1, 2)][-HISTORY_TURNS:]
    if not pairs:
        return question
    history = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in pairs)
    return f"Earlier in this conversation:\n{history}\n\nCurrent question: {question}"


def render_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for i, step in enumerate(msg.get("steps", []), 1):
            with st.expander(f"Code run, step {i}"):
                st.code(step["code"], language="python")
                st.text(step["output"])


def render_chat(df: pd.DataFrame, api_key: str, model_name: str, categories):
    st.caption("Answers are computed by pandas code the agent writes; open each step to check it. "
               "The column names and the first rows of the data are sent to OpenAI.")
    if not api_key:
        st.info("Add an OpenAI API key in the sidebar to use the chat.")
        return

    messages = st.session_state.setdefault("messages", [])
    for msg in messages:
        render_message(msg)

    question = st.chat_input("Ask about your transactions, e.g. 'How much did I spend on dining?'")
    if not question:
        return
    user_msg = {"role": "user", "content": question}
    render_message(user_msg)
    with st.spinner("Writing and running pandas code..."):
        try:
            agent = build_agent(df, api_key, model_name, categories)
            result = agent.invoke({"input": with_history(question, messages)})
            reply = {"role": "assistant", "content": result["output"], "steps": extract_steps(result)}
        except Exception as exc:  # surface agent/API errors instead of crashing the app
            reply = {"role": "assistant", "content": f"Something went wrong: `{exc}`", "steps": []}
    messages += [user_msg, reply]
    render_message(reply)


def main():
    st.set_page_config(page_title="Gen-BI Financial Analytics", layout="wide")
    st.title("Gen-BI Financial Analytics")
    st.markdown(f"Transactions are categorised with **{EMBEDDING_MODEL}** sentence embeddings + "
                "**logistic regression**; questions are answered by a **LangChain** pandas agent.")

    pipeline, label_encoder = load_classifier()
    metrics = load_metrics()

    with st.sidebar:
        st.header("Data")
        uploaded = st.file_uploader("Upload a CSV statement (Date, Transaction Details, Amount)", type=["csv"])
        if st.button("Load sample statement", use_container_width=True):
            st.session_state["raw"] = pd.read_csv(DATA / "sample_statement.csv")
            st.session_state["messages"] = []
        st.divider()
        st.header("Chat")
        api_key = st.text_input("OpenAI API key", type="password")
        model_name = st.text_input("Model", value="gpt-4o-mini")
        if metrics:
            st.divider()
            um = metrics["unseen_merchants"]
            s = um["scores"]
            st.caption(
                f"Classifier accuracy on {um['n_test_merchants']} merchants it never saw in training: "
                f"**{s['embedding_logreg']['accuracy']:.0%}** "
                f"(embeddings + XGBoost: {s['embedding_xgboost']['accuracy']:.0%}, "
                f"TF-IDF baseline: {s['tfidf_logreg']['accuracy']:.0%}). See `evaluate.py`."
            )

    if uploaded is not None:
        st.session_state["raw"] = pd.read_csv(uploaded)
    if "raw" not in st.session_state:
        st.info("Upload a statement or load the sample statement from the sidebar.")
        return

    df, note = prepare(st.session_state["raw"], pipeline, label_encoder)
    if df is None:
        st.error(note)
        return
    if note:
        st.warning(note)

    tab_dash, tab_ledger, tab_chat = st.tabs(["Dashboard", "Ledger", "Ask your data"])
    with tab_dash:
        render_dashboard(df)
    with tab_ledger:
        render_ledger(df)
    with tab_chat:
        render_chat(df, api_key, model_name, list(label_encoder.classes_))


if __name__ == "__main__":
    main()
