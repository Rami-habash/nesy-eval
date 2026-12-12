"""
Experiment choices and token pricing.
NOTE: Adding new unapproved API params may require modification in validation.py
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#============ Config ============#
# models
MODELS = {
    "gpt-6-luna": ["none", "low"] # set <"model" : None> for default
}

# which pipeline to test, in execution order
METHODS = ["base", "logiclm", "symbcot"]
BATCH_SIZES = {
    # Logic-LLM/baselines/gpt3_baseline.py --mode Direct
    "base": 25,
    # Logic-LLM/baselines/gpt3_baseline.py --mode CoT and Logic-LLM/models/logic_program.py
    "logiclm": 50,
    # SymbCoT/symbcot.py and SymbCoT/verifier.py
    "symbcot": 100,
}

DATASETS = ["FOLIO", "ProofWriter"]
N_SAMPLES = 25  # 0 uses the COMPLETE supplied split
SPLIT = "dev"
MAX_NEW_TOKENS = 16384
RESULTS_DIR = PROJECT_ROOT / "src" / "results"

# Explicit API compatibility options; None removes a paper's default parameter.
# Adding new API parameters may require explicitly allowing them in validation.py.
# Unlisted model names are accepted and retain the original request parameters.
MODEL_OPTIONS = {
    "gpt-6-luna": {
        "max_tokens": None, "max_completion_tokens": MAX_NEW_TOKENS,
        "stop": None, "temperature": None, "top_p": None,
    },
}

# (uncached_in, cached_in, cache_write, out) USD prices per million tokens
# Add verified rates for the selected models before calculating costs.
PRICE_TABLE = {
    "gpt-6-luna": (0.10, 0.01, 0.125, 0.50),
}
#================================#
