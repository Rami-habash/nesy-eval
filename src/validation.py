"""
Validate experiment settings, local dependencies, and model availability.

The primary goal of this file is error handling functions before avtually starting a run.
This prevents any wasted runs or API calls driven by user misinput in settings.py.
"""
import importlib.util
import json
import os
import platform

from . import settings

#=================================================#
# Ensuring if settings parameters actually exist
#=================================================#

def validate_settings():
    """Validate experiment choices without calling a model or creating files."""
    for name, values in (("METHODS", settings.METHODS), ("DATASETS", settings.DATASETS)):
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"{name} must be a list of nonempty names")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate names in {name}")
    if not isinstance(settings.MODELS, dict) or not settings.MODELS or any(
            not isinstance(model, str) or not model.strip() for model in settings.MODELS):
        raise ValueError("MODELS must map model names to efforts: None, a string, or a list")
    if not settings.DATASETS or not settings.METHODS:
        raise ValueError("Select models, datasets, and at least one method")
    if set(settings.METHODS) - {"base", "logiclm", "symbcot"}:
        raise ValueError("Supported methods: base, logiclm, symbcot")
    if not isinstance(settings.BATCH_SIZES, dict) or set(settings.BATCH_SIZES) - {"base", "logiclm", "symbcot"}:
        raise ValueError("BATCH_SIZES must map methods to positive integers")
    for method in settings.METHODS:
        size = settings.BATCH_SIZES.get(method)
        if type(size) is not int or size <= 0:
            raise ValueError(f"BATCH_SIZES[{method!r}] must be a positive integer")
    if set(settings.DATASETS) - {"FOLIO", "ProofWriter"}:
        raise ValueError("The current evaluator supports FOLIO and ProofWriter")
    if not isinstance(settings.N_SAMPLES, int) or settings.N_SAMPLES < 0:
        raise ValueError("N_SAMPLES must be a nonnegative integer")
    if not isinstance(settings.MAX_NEW_TOKENS, int) or settings.MAX_NEW_TOKENS <= 0:
        raise ValueError("MAX_NEW_TOKENS must be a positive integer")
    if settings.SPLIT not in ("dev", "test", "train"):
        raise ValueError("SPLIT must be dev, test, or train")
    for model, selected_efforts in settings.MODELS.items():
        efforts = selected_efforts if isinstance(selected_efforts, list) else [selected_efforts]
        if not efforts or any(effort is not None and (
                not isinstance(effort, str) or not effort.strip()) for effort in efforts):
            raise ValueError(f"Efforts for {model} must be None or nonempty strings")
        if len(efforts) != len(set(efforts)):
            raise ValueError(f"Duplicate efforts for {model}")
        options = settings.MODEL_OPTIONS.get(model, {})
        if not isinstance(options, dict) or any(not isinstance(key, str) for key in options) or set(options) & {
                "model", "messages", "prompt", "api_key", "stream", "n", "reasoning_effort"}:
            raise ValueError(f"Invalid request options for {model}")
        json.dumps(options, allow_nan=False)
        if any(effort is not None for effort in efforts) and model in (
                "text-davinci-002", "code-davinci-002", "text-davinci-003"):
            raise ValueError("Historical completion models do not accept reasoning effort")
    for dataset in settings.DATASETS:
        path = settings.PROJECT_ROOT / "Logic-LLM" / "data" / dataset / f"{settings.SPLIT}.json"
        if not path.is_file():
            raise FileNotFoundError(path)


#=================================================#
# Making sure the development environment is ready
#=================================================#
def check_dependencies():
    """Report local setup problems before launching paper scripts."""
    required = {"openai", "backoff", "tqdm"}
    if "logiclm" in settings.METHODS:
        required.update({"nltk", "pyke", "constraint", "z3", "ply", "func_timeout"})
    if "symbcot" in settings.METHODS:
        required.add("retrying")
    problems = [f"Missing Python dependency: {name}" for name in sorted(required)
                if importlib.util.find_spec(name) is None]
    if "logiclm" in settings.METHODS and "FOLIO" in settings.DATASETS:
        prover = settings.PROJECT_ROOT / "Logic-LLM/models/symbolic_solvers/Prover9/bin/prover9"
        if not prover.is_file() or not os.access(prover, os.X_OK):
            problems.append(f"Missing executable: {prover}")
        elif platform.system() == "Darwin":
            with prover.open("rb") as infile:
                if infile.read(4) == b"\x7fELF":
                    problems.append("Bundled Prover9 is a Linux binary; a macOS build is required")
    if problems:
        raise RuntimeError("\n".join(problems))


def check_model_availability(model):
    """Ask the configured provider about the model; do not maintain a whitelist."""
    import openai
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in the environment")
    openai.api_key = os.environ["OPENAI_API_KEY"]
    return openai.Model.retrieve(model)


