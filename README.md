# DataSage

An autonomous AI data analyst agent. Upload any CSV, ask a question in plain English, and the agent figures out the answer on its own: it plans, writes Python code, runs it, reads the output, fixes its own errors, and iterates until it has enough evidence to answer - with every step visible in the UI.

Built on the Anthropic Claude API (tool use) and Streamlit.

## What Makes It an Agent

This isn't a chatbot with a canned prompt. The model decides its own trajectory:

```
question
   -> model plans an approach
   -> writes Python against the dataframe        (tool call)
   -> code executes locally, output goes back    (tool result)
   -> model reads the output
        - error? it reads the traceback and rewrites the code
        - needs more evidence? it runs another step
        - chart would help? it plots one
   -> repeats until it can answer with real numbers
```

The loop is implemented manually (rather than with an SDK runner) so the UI can surface every intermediate step: the agent's reasoning, each code block, each execution result, and any charts it drew.

## Example Questions

With the built-in e-commerce sample data:

- Which product category drives the most revenue, and is it growing month over month?
- Do discounts actually increase quantity sold, or just erode revenue?
- Which region has the worst return rate and what products are responsible?
- Plot weekly revenue by channel and tell me what stands out.

The agent handles any CSV, not just the sample - it inspects the schema first and adapts.

## Implementation Notes

- Model: `claude-opus-4-8` with adaptive thinking
- One tool, `run_python`, defined with a strict JSON schema (`strict: true`) so tool inputs always validate
- Each execution runs with the dataframe as `df` plus pandas/numpy/matplotlib in scope; stdout and figures are captured and fed back
- Failed executions are returned with `is_error: true` so the model treats the traceback as a signal to self-correct
- Iteration is capped at 12 steps as a cost guard

## Project Structure

```
datasage-agent/
    app.py           Streamlit chat UI, renders each agent step live
    agent.py         the agentic loop (plan -> code -> observe -> iterate)
    tools.py         python execution tool with stdout/figure capture
    sample_data.py   e-commerce orders generator for the demo
    .env.example     copy to .env and add your API key
    requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY (get one at platform.claude.com)

streamlit run app.py
```

Load the sample data from the sidebar and ask one of the example questions above.

## A Note on Code Execution

The agent's code runs in the local Python process - reasonable for analyzing your own data on your own machine, which is what this is for. If you ever wanted to host this for other people, you'd swap `tools.py` for real isolation (a container, or Anthropic's server-side code execution tool).

## Ideas for Later

- Swap local exec for Anthropic's sandboxed code execution tool
- Multi-file support with joins across datasets
- Memory: let the agent save findings and reuse them across sessions
- Export a finished analysis as a notebook
