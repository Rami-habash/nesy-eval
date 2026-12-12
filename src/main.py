"""Run from the repository root with: python -m src.main."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

from . import settings
from .load_results import index_rows, load_run, normalize_label, read_results
from .metrics import load_and_calculate_results
from .validation import check_dependencies, check_model_availability, validate_settings


def build_experiment_plan(directory):
    """Build commands and result selections; no files or API requests are created."""
    #=====================================================================#
    # Validate run command and init
    #=====================================================================#
    validate_settings()
    directory = Path(directory).resolve()
    logic = settings.PROJECT_ROOT / "Logic-LLM"
    symbcot = settings.PROJECT_ROOT / "SymbCoT"
    output_roots = {"base": logic / "outputs" / "runs" / directory.name,
                    "logiclm": logic / "outputs" / "runs" / directory.name,
                    "symbcot": symbcot / "outputs" / "runs" / directory.name}
    stages, runs, datasets = [], [], {}

    def result_path(folder, filename):
        path = (folder / filename).resolve()
        if not any(path.is_relative_to(root.resolve()) for root in output_roots.values()):
            raise ValueError("Model name produces an output path outside the experiment directory")
        return path

    # Command line helpers. Compatible with logiclm and symbcot command line arguments
    def stage(script, cwd, arguments, result, usage=None):
        if not script.is_file():
            raise FileNotFoundError(script)
        command = [sys.executable, "-B", str(script)]
        for key, value in arguments.items():
            if value is not None:
                command.extend([f"--{key}", str(value)])
        stages.append({"command": command, "cwd": cwd, "result": result, "usage": usage,
                       "configuration": (model, effort, dataset), "method": method})

    def selection(dataset, model, effort, method, result, usage):
        runs.append({"name": directory.name, "dataset": dataset, "model": model, "method": method,
                     "reasoning_effort": effort,
                     "dataset_file": str(directory / "data" / dataset / f"{settings.SPLIT}.json"),
                     "results_file": str(result), "usage_files": list(map(str, usage))})

    #=====================================================================#
    # Iterate and run user's settings
    #=====================================================================#

    for dataset in settings.DATASETS:
        source = logic / "data" / dataset / f"{settings.SPLIT}.json"
        rows = read_results(source)
        if not rows:
            raise ValueError(f"Empty dataset: {source}")
        index_rows(rows, source)
        if any(normalize_label(row.get("answer")) is None for row in rows):
            raise ValueError(f"Invalid ground truth in {source}")
        datasets[dataset] = rows[:settings.N_SAMPLES] if settings.N_SAMPLES else rows

    # Handle every run starting at the model and effort level the user selects
    for model_index, (model, selected_efforts) in enumerate(settings.MODELS.items(), 1):
        efforts = selected_efforts if isinstance(selected_efforts, list) else [selected_efforts]
        for effort_index, effort in enumerate(efforts, 1):
            for dataset in settings.DATASETS:
                relative_folder = Path(f"model_{model_index}") / f"effort_{effort_index}" / dataset
                common = {"dataset_name": dataset, "split": settings.SPLIT, "model_name": model,
                          "data_path": directory / "data", "max_new_tokens": settings.MAX_NEW_TOKENS,
                          "reasoning_effort": effort,
                          "request_options": json.dumps(settings.MODEL_OPTIONS.get(model, {}))}
                prefix = f"{dataset}_{settings.SPLIT}_{model}"
                # Stage and select calls for each specific run: base, logiclm, and symbcot
                for method in settings.METHODS:
                    batched = {**common, "batch_size": settings.BATCH_SIZES[method]}
                    output = output_roots[method] / relative_folder / method
                    usage = output / "usage.jsonl"
                    if method == "base":
                        result = result_path(output, f"Direct_{prefix}.json")
                        stage(logic / "baselines/gpt3_baseline.py", logic / "baselines",
                              {**batched, "mode": "Direct", "demonstration_path": logic / "baselines/icl_examples",
                               "save_path": output, "usage_file": usage}, result, usage)
                        selection(dataset, model, effort, method, result, [usage])
                    elif method == "logiclm":
                        # CoT is a fallback dependency; also report its existing predictions.
                        fallback = output / "fallback"
                        cot_result = result_path(fallback, f"CoT_{prefix}.json")
                        cot_usage = fallback / "usage.jsonl"
                        stage(logic / "baselines/gpt3_baseline.py", logic / "baselines",
                              {**batched, "mode": "CoT", "demonstration_path": logic / "baselines/icl_examples",
                               "save_path": fallback, "usage_file": cot_usage}, cot_result, cot_usage)
                        selection(dataset, model, effort, "cot", cot_result, [cot_usage])
                        programs = result_path(output / "programs", f"{prefix}.json")
                        stage(logic / "models/logic_program.py", logic,
                              {**batched, "save_path": output / "programs",
                               "usage_file": usage}, programs, usage)
                        result = result_path(output / "predictions", f"{prefix}_backup-LLM.json")
                        stage(logic / "models/logic_inference.py", logic,
                              {"dataset_name": dataset, "split": settings.SPLIT, "model_name": model,
                               "logic_program_file": programs, "save_path": output / "predictions",
                               "backup_strategy": "LLM", "backup_LLM_result_path": cot_result}, result)
                        selection(dataset, model, effort, method, result, [usage, cot_usage])
                    else:
                        result = result_path(output / "reasoning", f"SymbCoT_{prefix}.json")
                        stage(symbcot / "symbcot.py", symbcot,
                              {**batched, "mode": "SymbCoT", "save_path": output / "reasoning",
                               "usage_file": usage}, result, usage)
                        selection(dataset, model, effort, method, result, [usage])
                        verified = result_path(output / "verified", f"SymbCoT_{prefix}_verified.json")
                        verification_usage = output / "verification_usage.jsonl"
                        stage(symbcot / "verifier.py", symbcot,
                              {**batched, "mode": "SymbCoT", "results_file": result,
                               "save_path": output / "verified", "usage_file": verification_usage},
                              verified, verification_usage)
                        selection(dataset, model, effort, "symbcot_verified",
                                  verified, [usage, verification_usage])
    return stages, runs, datasets


def run_experiments():
    """Launch the original paper entry points and retain native outputs per experiment."""
    load_dotenv(settings.PROJECT_ROOT / ".env", override=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    owner = "SymbCoT" if settings.METHODS == ["symbcot"] else "Logic-LLM"
    directory = (settings.PROJECT_ROOT / owner / "outputs" / "runs" / f"run_{stamp}").resolve()
    stages, runs, datasets = build_experiment_plan(directory) # set plan

    # Error handling
    check_dependencies()
    for model in settings.MODELS:
        check_model_availability(model)
    directory.mkdir(parents=True, exist_ok=False)

    # prepare to run
    for dataset, rows in datasets.items():
        path = directory / "data" / dataset / f"{settings.SPLIT}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    manifest = {"runs": runs, "methods": settings.METHODS, "models": settings.MODELS,
                "batch_sizes": settings.BATCH_SIZES,
                "model_options": settings.MODEL_OPTIONS,
                "max_new_tokens": settings.MAX_NEW_TOKENS, "prices": settings.PRICE_TABLE}
    (directory / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    configurations = {}
    for index, item in enumerate(stages, 1):
        pipelines = configurations.setdefault(item["configuration"], {})
        pipelines.setdefault(item["method"], []).append((index, item))

    #======================================================
    # Run all configured modes
    #======================================================

    def run_pipeline(pipeline_stages):
        for index, item in pipeline_stages:
            item["result"].parent.mkdir(parents=True, exist_ok=True)
            if item["usage"] is not None:
                item["usage"].parent.mkdir(parents=True, exist_ok=True)
                item["usage"].touch(exist_ok=False)
            model, effort, dataset = item["configuration"]
            print(f"Stage {index}/{len(stages)} [{item['method']} / {model} / {effort} / {dataset}]: "
                  f"{Path(item['command'][2]).name}", flush=True)
            log = item["result"].parent / f"{Path(item['command'][2]).stem}.log"
            with log.open("w", encoding="utf-8") as logfile:
                # Run command line args
                subprocess.run(item["command"], cwd=item["cwd"], env=environment,
                               stdout=logfile, stderr=subprocess.STDOUT, check=True)
            if not item["result"].is_file():
                raise FileNotFoundError(f"Stage did not produce {item['result']}; inspect {log}")
            if not read_results(item["result"]):
                raise RuntimeError(f"Stage produced no predictions: {item['result']}; inspect {log}")

    # Each combination fully runs and waits for e/o so LogicLM's solver cache stays exclusive.
    with ThreadPoolExecutor(max_workers=len(settings.METHODS)) as executor:
        for pipelines in configurations.values():
            futures = [executor.submit(run_pipeline, items) for items in pipelines.values()]
            for future in as_completed(futures):
                future.result()
    print(f"Run selections saved in {directory}; native outputs are in each method repository")
    return runs

#======================================================
# Metrics.py
#======================================================

def evaluate_runs(runs):
    """Evaluate the result selections produced by the experiment runner."""
    records, selections = [], {}
    for run in runs:
        name = run["name"]
        output = load_run(run, settings.PROJECT_ROOT)
        # Check already-loaded rows: every method must use the same IDs and ground-truth labels.
        gold = {row["id"]: row["label"] for row in output["rows"]}
        dataset = run["dataset"]
        if dataset in selections and selections[dataset] != gold:
            raise ValueError(f"Unmatched samples or gold labels for {dataset}: {name}")
        selections[dataset] = gold
        result = load_and_calculate_results(
            {run["method"]: output}, run["model"], settings.PRICE_TABLE,
        )[run["method"]]
        records.append({"Run": name, "Dataset": dataset, "Model": run["model"],
                        "Effort": run.get("reasoning_effort"),
                        "Method": run["method"], "result": result})
    return records


#======================================================
# Format and store evaluation metrics per run
#======================================================

def save_analysis(records):
    """Save calculated results for the summary notebook."""
    saved = []
    for record in records:
        result = record["result"]
        saved.append({**record, "result": {
            **result,
            "predictions_file": str(result["predictions_file"]),
            "usage_files": [str(path) for path in result["usage_files"]],
        }})
    text = json.dumps(saved, indent=2, allow_nan=False) + "\n"
    # save in results/ timestamped
    stamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y%m%d_%H%M%S_%f_%Z")
    path = Path(settings.RESULTS_DIR) / f"analysis_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as outfile:
        outfile.write(text)
    return path



def main():
    runs = run_experiments()
    records = evaluate_runs(runs)
    saved = save_analysis(records)
    print(f"Analysis saved in {saved}")
    for record in records:
        result = record["result"]
        cost = result["estimated_cost_usd"]
        cost_text = f"${cost:.6f}" if cost is not None else "unavailable"
        fallback_text = (f" | fallbacks={result['fallback_count']}/{result['total']} "
                         f"({result['fallback_rate']:.2%})") if record["Method"] == "logiclm" else ""
        # Aside from printing we can also look at these better using summary.ipynb
        print(f"{record['Run']} | {record['Dataset']} | {record['Model']} | "
              f"{record['Method']} | n={result['total']} | "
              f"accuracy={result['accuracy']:.2%} | F1={result['macro_average']['f1']:.2%} | "
              f"unanswered={result['unanswered']} | missing={result['missing']} | cost={cost_text}"
              f"{fallback_text}")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Configure src/settings.py; this entry point takes no arguments.")
    main()
