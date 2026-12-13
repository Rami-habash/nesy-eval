# NeSy evaluation

**Latest report:** [Report 2 (PDF)](report/q2_report.pdf) · [LaTeX source](report/q2_report.tex)

Compare direct language-model answers, LogicLM, and SymbCoT on FOLIO and ProofWriter, including accuracy, token usage, and estimated costs.

## Setup

Use Python **3.11.18** in a conda environment. From the repository root:

```bash
git submodule update --init --recursive
conda create -n nesy-eval python=3.11.18 pip -y
conda activate nesy-eval
python -m pip install -r requirements.txt
```

Create `.env` in the repository root:

```dotenv
OPENAI_API_KEY="your-api-key"
```

Keep the pinned dependencies: the method code uses an older OpenAI SDK, and Pyke requires Python below 3.12.

**macOS:** LogicLM on FOLIO needs a native Prover9 executable. The bundled binary is for Linux. Build from the bundled source in a temporary copy using Apple Command Line Tools:

```bash
make -B -C ladr lib CC=clang XFLAGS=-std=gnu89
make -B -C provers.src prover9 CC=clang XFLAGS=-std=gnu89
```

Run these commands inside that source copy, then back up and replace `Logic-LLM/models/symbolic_solvers/Prover9/bin/prover9` with the built `provers.src/prover9`. See the [upstream build instructions](Logic-LLM/models/symbolic_solvers/Prover9/README.make).

## Configure and run

Edit `src/settings.py`:

```python
METHODS = ["base", "logiclm", "symbcot"]
MODELS = {"gpt-6-luna": ["none", "low"]}
DATASETS = ["FOLIO", "ProofWriter"]
N_SAMPLES = 10  # First ten examples; 0 uses the full split.
```

Use `None` as a model's effort to omit that API parameter. Set `BATCH_SIZES` for concurrency, `MODEL_OPTIONS` for model-specific API parameters, and `PRICE_TABLE` for USD rates per million tokens in this order: input, cached input, cache writes, output.

```bash
python -m src.main
```

The runner validates settings, launches the selected methods, and saves their evaluation. Running experiments makes paid API calls.

- `base`: few-shot Direct baseline.
- `logiclm`: symbolic translation and inference with CoT fallback, without self-refinement. The existing CoT predictions are also reported separately.
- `symbcot`: reports both the initial and verified predictions.

The method directories are submodules of the [LogicLM fork](https://github.com/Rami-habash/Logic-LLM) and [SymbCoT fork](https://github.com/Rami-habash/SymbCoT). Adaptations add API compatibility, usage logging, batching, and configurable file paths. LogicLM also has stricter output-format instructions; these runs are adapted evaluations rather than exact reproductions of the original paper. Original parsing, solver, retry, and fallback behavior is retained.

## View results

```bash
python -m jupyterlab src/summary.ipynb
```

In the notebook, use `FILE = None` for the latest analysis, or a saved `analysis_...json` filename, then Run All.

- `src/results/`: dated analysis JSON files read by the notebook.
- `Logic-LLM/outputs/runs/` and `SymbCoT/outputs/runs/`: native predictions, usage logs, and stage logs.

Costs use logged usage and configured prices. LogicLM includes CoT cost only for samples that trigger fallback. Reported methods share some calls, so do not sum their costs as the experiment bill. Missing usage leaves costs unavailable; older analyses without cache-write counts display no cost in the notebook.

API keys, generated runs, analyses, and report build files are ignored by Git.
