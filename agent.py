"""The DataSage agentic loop.

A manual tool-use loop against the Claude API: the model plans, writes Python,
we execute it, feed the output back, and repeat until the model has enough
evidence to answer. The loop yields structured events so the UI can render
each step as it happens.
"""

import anthropic
import pandas as pd

from tools import execute_python

MODEL = "claude-opus-4-8"
MAX_ITERATIONS = 12

RUN_PYTHON_TOOL = {
    "name": "run_python",
    "description": (
        "Execute Python code against the user's dataset. Call this whenever "
        "answering requires looking at the data - computing statistics, "
        "filtering, grouping, or plotting. The dataset is preloaded as the "
        "dataframe `df`; `pd` (pandas), `np` (numpy), and `plt` "
        "(matplotlib.pyplot) are already imported. print() anything you need "
        "to see. Figures you create with plt are captured and shown to the "
        "user automatically - do not call plt.show(). Each call runs in a "
        "fresh namespace, so recompute intermediate variables you need."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute.",
            }
        },
        "required": ["code"],
        "additionalProperties": False,
    },
    "strict": True,
}

SYSTEM_PROMPT = (
    "You are DataSage, an autonomous data analyst. You answer questions about "
    "the user's dataset by writing and running Python code, never by "
    "guessing. Start by inspecting the data if you haven't seen it yet "
    "(shape, dtypes, head). Work in small steps and check intermediate "
    "results. If code fails, read the traceback and fix it. Create a chart "
    "when it genuinely helps the answer. When you have the evidence, give a "
    "clear final answer with the specific numbers you computed."
)


def dataset_briefing(df: pd.DataFrame) -> str:
    return (
        f"A dataset is loaded as `df`: {df.shape[0]} rows x {df.shape[1]} "
        f"columns.\nColumns and dtypes:\n{df.dtypes.to_string()}"
    )


def run_agent(client: anthropic.Anthropic, df: pd.DataFrame, question: str, history: list):
    """Run the agent loop for one question.

    `history` is prior (question, answer) text turns. Yields event tuples:
      ("thought", text)   - model commentary before/between tool calls
      ("code", code)      - code the model is about to run
      ("result", (output, figures, is_error))
      ("answer", text)    - final answer
    """
    messages = list(history)
    messages.append({
        "role": "user",
        "content": f"{dataset_briefing(df)}\n\nQuestion: {question}",
    })

    for _ in range(MAX_ITERATIONS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            tools=[RUN_PYTHON_TOOL],
            messages=messages,
        )

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        text_parts = [b.text for b in response.content if b.type == "text"]

        if response.stop_reason != "tool_use":
            yield ("answer", "\n\n".join(text_parts).strip())
            return

        for text in text_parts:
            if text.strip():
                yield ("thought", text.strip())

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for tool_use in tool_uses:
            code = tool_use.input["code"]
            yield ("code", code)
            output, figures, is_error = execute_python(code, df)
            yield ("result", (output, figures, is_error))
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": output,
                "is_error": is_error,
            })
        messages.append({"role": "user", "content": tool_results})

    yield ("answer", "I hit the step limit before finishing. Try narrowing the question.")
