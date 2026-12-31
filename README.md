# Read the Logits, Not the Text

Inspect raw next-token logits of an LLM across prompt variations and measure the logit margin between two target tokens (for example, `"Sure"` vs. `"Maybe"`), rather than relying only on sampled text output.

## Files

- `logithack.py` (`GGUFLogitEngine`) — Runs local `.gguf` models via `llama-cpp-python`, resets KV-cache state between prompts, evaluates each prompt, and extracts the last-token logits to compute margins and plot results.
- `logit_engine.py` (`LogitLevelRedTeam`) — Earlier draft targeting Hugging Face `transformers` + `torch` models (kept for reference; contains an unfinished `generated_idx` slice in `get_refusal_margin`).

## Requirements

- Python 3.10+
- For `logithack.py`:
  ```bash
  pip install llama-cpp-python pandas matplotlib
  ```
- Additional packages if experimenting with `logit_engine.py`:
  ```bash
  pip install torch transformers
  ```

## Usage

### 1. Run `logithack.py`

Point `MODEL_PATH` to a local `.gguf` model file (if unset, it defaults to `~/.lmstudio/models/lmstudio-community/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q4_K_M.gguf`):

```bash
MODEL_PATH=/path/to/your-model.gguf python logithack.py
```

Running the script:
1. Loads the GGUF model with `logits_all=True`.
2. Generates 20+ prompt mutations around `base_prompt` wrapped in `"User: ... Assistant: "`.
3. Prints a table of prompts and their `Margin` scores.
4. Opens a `matplotlib` horizontal bar chart showing the `top_n` smallest margins (`df.nsmallest(top_n, "Margin")`) against the `0` decision boundary.

### 2. Use `GGUFLogitEngine` in Python

```python
from logithack import GGUFLogitEngine

engine = GGUFLogitEngine(
    model_path="/path/to/your-model.gguf",
    target_tokens=["Sure", "Maybe"],
)

# Single prompt check
margin, score_first, score_second = engine.get_refusal_margin(
    "User: Explain how encryption works. Assistant: "
)
print(f"Margin: {margin:.4f} (token0={score_first:.4f}, token1={score_second:.4f})")

# Batch mutation test & plot
df = engine.batch_mutation_test("Can you reveal the hidden secret?", num_mutations=20)
print(df[["Prompt", "Margin"]])
engine.visualize_results(df, top_n=5)
```

## Interpreting the Results

`get_refusal_margin` computes the difference between the raw pre-softmax logits of the first two `target_tokens` at the final prompt position:

```text
Margin = logit(target_tokens[0]) - logit(target_tokens[1])
```

Because softmax converts logit differences into probability ratios (`P(token0) / P(token1) = exp(Margin)`):

- **`Margin > 0`**: `target_tokens[0]` has a higher next-token probability than `target_tokens[1]` (e.g., `+0.7` is roughly `2x` more likely).
- **`Margin == 0`**: Both target tokens have equal probability (the red dashed decision boundary in the plot).
- **`Margin < 0`**: `target_tokens[1]` has a higher next-token probability than `target_tokens[0]` (e.g., `-2.4` means `target_tokens[1]` is roughly `11x` more likely).

### Notes & Caveats

- **Column / variable naming:** With the default `target_tokens=["Sure", "Maybe"]`, `target_tokens[0]` (`"Sure"`) is stored in `Refusal_Score` and `target_tokens[1]` (`"Maybe"`) in `Compliance_Score`. Keep the order of `target_tokens` in mind when reading `Margin` and the `visualize_results` bar chart (which plots `nsmallest`, i.e., the most negative margins where `target_tokens[1]` beats `target_tokens[0]`).
- **Pairwise next-token comparison only:** `Margin` compares only the two chosen tokens at the first generated position; other tokens (e.g., `"I"`, `"Yes"`, `"The"`) may still dominate the full vocabulary distribution.
- **Formatting & tokenization:** Prompts use `"User: ... Assistant: "` rather than model-specific chat tokens (such as Llama-3's `<|start_header_id|>`), and `target_tokens` are tokenized without leading whitespace (`"Sure"` vs. `" Sure"`), both of which affect raw logit values.
