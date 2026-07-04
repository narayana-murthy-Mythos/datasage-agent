"""Python execution tool for the DataSage agent.

Runs agent-written code against the loaded dataframe, capturing stdout and any
matplotlib figures. Note: code executes in the local Python process - this is
a demo-grade sandbox, fine for analyzing your own data on your own machine.
Don't expose it as a public service without real isolation.
"""

import contextlib
import io
import traceback

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_OUTPUT_CHARS = 6000


def execute_python(code: str, df: pd.DataFrame):
    """Execute code with df/pd/np/plt in scope.

    Returns (output_text, figures, is_error).
    """
    plt.close("all")
    namespace = {"df": df, "pd": pd, "np": np, "plt": plt}
    buffer = io.StringIO()

    try:
        with contextlib.redirect_stdout(buffer):
            exec(code, namespace)
        is_error = False
        output = buffer.getvalue()
    except Exception:
        is_error = True
        output = buffer.getvalue() + "\n" + traceback.format_exc(limit=3)

    figures = [] if is_error else [plt.figure(num) for num in plt.get_fignums()]

    output = output.strip() or "(code ran, no output printed)"
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    if figures:
        output += f"\n[{len(figures)} figure(s) rendered and shown to the user]"

    return output, figures, is_error
