"""Read native paper outputs and align predictions with the selected dataset."""
import json
import importlib.util
from functools import lru_cache
from pathlib import Path

#==================================================#
# HELPERS
#==================================================#

def read_results(path):
    """Read a JSON array or JSONL file into rows."""
    path = Path(path)
    with path.open(encoding="utf-8") as infile:
        rows = ([json.loads(line) for line in infile if line.strip()]
                if path.suffix == ".jsonl" else json.load(infile))
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of result objects: {path}")
    return rows


# Only dataset labels are classes; a missing label is None, never Unknown.
def normalize_label(value):
    """Map the FOLIO/ProofWriter ABC options into our metric labels."""
    text = str(value).strip().lower()
    labels = {"a": "True", "b": "False", "c": "Unknown",
              "true": "True", "false": "False", "unknown": "Unknown",
              "uncertain": "Unknown"}
    return labels.get(text)


@lru_cache(maxsize=3) # base, cot, logiclm
def logiclm_evaluator(method):
    """Load the paper's original extraction function without changing its code."""
    folder = "baselines" if method in ("base", "cot") else "models"
    path = Path(__file__).resolve().parent.parent / "Logic-LLM" / folder / "evaluation.py"
    spec = importlib.util.spec_from_file_location(f"logiclm_{folder}_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def index_rows(rows, source):
    indexed = {}
    for row in rows:
        sample_id = row.get("id")
        if not isinstance(sample_id, (str, int)) or isinstance(sample_id, bool):
            raise ValueError(f"Missing or invalid sample ID in {source}")
        if sample_id in indexed:
            raise ValueError(f"Duplicate sample ID {sample_id!r} in {source}")
        indexed[sample_id] = row
    return indexed

#===========================================================#
# Extracting results from logiclm and symbcot after running
#===========================================================#
def prediction(row, method):
    if method in ("base", "cot", "logiclm"):
        # Same indicator search as the paper's evaluate_QA, using its own get_choice.
        get_choice = logiclm_evaluator(method).get_choice
        value = row.get("predicted_answer")
        text = value.strip() if value is not None else ""
        choice = get_choice(text)
        # repurposing Logic-LLM/baselines/evaluations.py get_choice() for our parsing
        if choice is None:
            for indicator in ["the correct option is", "the correct answer is",
                              "The correct answer is", "The correct option is",
                              "Thus, the answer is"]:
                if text.find(indicator) >= 0:
                    choice = get_choice(text.split(indicator)[1].strip())
                    break
        return {"A": "True", "B": "False", "C": "Unknown"}.get(choice)
    # Follow SymbCoT's own evaluator: use its saved choice and original-answer fallback.
    choice = row.get("predicted_choice", "").strip().lower()
    if row.get("predicted_answer") == "No final answer found in the text." and "original_answer" in row:
        choice = row["original_answer"]
        # mapping
        choice = {"true": "a", "false": "b", "unknown": "c"}.get(choice, choice)
    return {"a": "True", "b": "False", "c": "Unknown"}.get(choice)


def load_run(run, project_root):
    """Load one configured run; missing predictions remain incorrect examples."""
    # We will use this function for every method
    method = run["method"]
    dataset_file = Path(project_root) / run["dataset_file"]
    predictions_file = Path(project_root) / run["results_file"]
    expected = index_rows(read_results(dataset_file), dataset_file)
    sample_ids = run.get("sample_ids")
    if sample_ids is not None:
        if len(set(sample_ids)) != len(sample_ids) or any(i not in expected for i in sample_ids):
            raise ValueError("Selected sample IDs must be unique and present in the dataset")
        expected = {i: expected[i] for i in sample_ids}
    if not expected:
        raise ValueError("No dataset examples selected")
    raw_rows = read_results(predictions_file) # load the method's prediction file
    if any("raw_logic_programs" in row and "predicted_answer" not in row for row in raw_rows):
        raise ValueError("Select solver prediction results, not generated logic program files")
    actual = index_rows(raw_rows, predictions_file)
    unexpected = actual.keys() - expected.keys()
    if unexpected:
        raise ValueError(f"Results contain unselected sample IDs: {list(unexpected)[:5]}")
    rows = []
    for sample_id, example in expected.items():
        gold = normalize_label(example.get("answer"))
        if gold is None:
            raise ValueError(f"Invalid ground truth for {sample_id}")
        source = actual.get(sample_id)
        if source is not None and "answer" in source and normalize_label(source["answer"]) != gold:
            raise ValueError(f"Result ground truth disagrees with dataset for {sample_id}")
        rows.append({"id": sample_id, "label": gold,
                     "label-AI": prediction(source, method) if source is not None else None,
                     "status": source.get("flag", "returned") if source is not None else "missing"})
    usage_files = list(dict.fromkeys(Path(project_root) / p for p in run.get("usage_files", [])))
    usage_rows = ([row for path in usage_files for row in read_results(path)]
                  if usage_files else raw_rows)
    cost_attribution_complete = True
    if method == "logiclm":
        fallback_ids = {row["id"] for row in rows
                        if row["status"] in ("parsing error", "execution error")}
        cot_usage = [row for row in usage_rows if row.get("stage") == "CoT"]
        mapped_cot_usage = [row for row in cot_usage
                            if isinstance(row.get("sample_id"), (str, int))
                            and not isinstance(row["sample_id"], bool)
                            and row["sample_id"] in expected]
        mapped_ids = {row["sample_id"] for row in mapped_cot_usage}
        # Old or incomplete logs cannot identify a fallback sample's exact CoT cost.
        if fallback_ids:
            cost_attribution_complete = (
                len(mapped_cot_usage) == len(cot_usage)
                and fallback_ids.issubset(mapped_ids)
            )
        usage_rows = ([row for row in usage_rows if row.get("stage") != "CoT"]
                      + [row for row in mapped_cot_usage if row["sample_id"] in fallback_ids])
    return {"predictions_file": predictions_file, "usage_files": usage_files,
            "rows": rows, "usage_rows": usage_rows,
            "missing": len(expected) - len(actual),
            "cost_attribution_complete": cost_attribution_complete}
