"""Compare unfused PDD students and Genie teachers with the Genie evaluators."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path


BENCHMARKS = {
    "unconditional": "examples/unconditional/experiment.yaml",
    "motifbench": "examples/motif_scaffolding/experiment.yaml",
    "rsvf": "examples/motif_scaffolding/experiment.yaml",
    "binderbench": "examples/binder_design/experiment.yaml",
}


def generate(args):
    import torch
    from lightning import Trainer, seed_everything
    from ml_collections import ConfigDict
    from genie3.config import load_experiment_config, to_generation_config
    from genie3.generation.config.data.sample_dataset import get_sample_dataset_config
    from genie3.generation.data.data_module import GenieDataModule
    from genie3.generation.distillation import build_teacher, load_config, load_student, block_length
    from genie3.generation.runner.runner import GenieRunner
    from genie3.generation.utils.feat_utils import prepare_tensor_features

    experiment = load_experiment_config(args.worker_config)
    raw = to_generation_config(experiment)
    if args.model == "student":
        network, saved = load_student(args.checkpoint)
        block_length(network.config, args.NFE)
        representation = saved["prot_rep_mode"]
        nfe = args.NFE
    else:
        network, model_config = build_teacher(load_config(args.config))
        representation = model_config.common.prot_rep_mode
        nfe = args.teacher_nfe
    dataset = get_sample_dataset_config(raw["dataset"]["source"])
    dataset.update(raw["dataset"])
    dataset.prot_rep_mode = representation
    dataset.outdir = raw["io"]["outdir"]
    config = ConfigDict({"dataset": dataset, "io": raw["io"], "compile": False, "inference": {}})

    class ComparisonRunner(GenieRunner):
        def __init__(self):
            super().__init__(config)
            self.model = network
            self.sampler = None

        def setup(self, stage):
            self.model.eval()

        def on_test_start(self):
            pass

        def test_step(self, batch, batch_idx):
            features = prepare_tensor_features(batch[0], reduce_dim=0)
            if args.model == "teacher":
                output = self.model.sample(
                    features, nfe, native_schedule=args.teacher_solver == "ddim" and args.teacher_schedule == "native",
                    euler=args.teacher_solver == "euler",
                )
            else:
                output = self.model.sample(features, nfe, solver=args.student_solver)
            if not torch.isfinite(output["xl"]).all():
                raise FloatingPointError("Non-finite generated coordinates")
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            return output

    runner = ComparisonRunner()
    # Reset after loading/initialization, so both models see identical random data and noise.
    seed_everything(args.seed, workers=True)
    Trainer(
        accelerator=args.accelerator, devices=1, deterministic=True,
        logger=False, enable_checkpointing=False,
    ).test(runner, datamodule=GenieDataModule(dataset))


def summarize(root, model, benchmark, nfe):
    """Keep per-problem metrics separate; count denominators from generated PDBs."""
    rows = []
    problems = [root] if (root / "pdbs").exists() else sorted(p for p in root.iterdir() if (p / "pdbs").is_dir())
    for problem in problems:
        result = problem / "results"
        row = {"benchmark": benchmark, "model": model, "NFE": nfe,
               "problem": problem.name, "generated": len(list((problem / "pdbs").glob("*.pdb"))),
               "results": str(result)}
        info = result / "info.csv"
        if info.exists():
            import pandas as pd
            frame = pd.read_csv(info)
            row["evaluated"] = len(frame)
            for metric in ("scrmsd", "sctm", "avg_plddt", "motif_calpha_rmsd",
                           "motif_backbone_rmsd", "motif_allatom_rmsd",
                           "motif_ca_rmsd", "motif_aa_rmsd",
                           "complex_scrmsd", "binder_ptm", "min_interaction_pae", "min_interface_pae"):
                if metric in frame:
                    mean = float(pd.to_numeric(frame[metric], errors="coerce").mean())
                    row[f"mean_{metric}"] = mean if math.isfinite(mean) else None
        for success in sorted(result.glob("successful*generation_info.csv")):
            with success.open() as stream:
                row[success.stem + "_count"] = sum(1 for _ in csv.DictReader(stream))
        binder = result / "v0_success" / "success_info.csv"
        if binder.exists():
            with binder.open() as stream:
                row["v0_success_count"] = sum(1 for _ in csv.DictReader(stream))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="distillation.yaml")
    parser.add_argument("--checkpoint", default="results/pdd_training/student.ckpt")
    parser.add_argument("--model", choices=("both", "teacher", "student"), default="both")
    parser.add_argument("--NFE", "--nfe", type=int, required=True,
                        help="Student backbone evaluations; must divide its N")
    parser.add_argument("--teacher-nfe", type=int, default=100)
    parser.add_argument("--student-solver", choices=("euler", "ddim"), default="euler")
    parser.add_argument("--teacher-solver", choices=("ddim", "euler"), default="ddim")
    parser.add_argument("--teacher-schedule", choices=("native", "continuous"), default="native")
    parser.add_argument("--benchmarks", nargs="+", choices=tuple(BENCHMARKS), default=list(BENCHMARKS))
    parser.add_argument("--samples", type=int, default=5, help="Per length or per problem")
    parser.add_argument("--max-tasks", type=int,
                        help="Maximum lengths or problems per benchmark, shared by teacher and student")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--outdir", default="results/pdd_comparison")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Use one length or problem per benchmark and one inverse-folded sequence per design")
    parser.add_argument("--fast-folding", action="store_true",
                        help="Evaluate every task, but use one inverse-folded sequence and one AlphaFold model/recycle for binders")
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--worker-config", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.NFE, args.teacher_nfe, args.samples) < 1:
        parser.error("NFE, teacher-nfe and samples must be positive")
    if args.max_tasks is not None and args.max_tasks < 1:
        parser.error("max-tasks must be positive")
    if args.quick and args.max_tasks is not None:
        parser.error("Choose either --quick or --max-tasks")
    if args.worker_config:
        generate(args)
        return

    import yaml
    from genie3.generation.distillation import load_config, block_length
    config = load_config(args.config)
    if args.model in ("both", "student"):
        # Validate against saved configuration, not a potentially edited YAML.
        import torch
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if saved.get("pdd_format") != 1:
            raise ValueError("Expected an unfused PDD checkpoint")
        block_length(saved["pdd_config"], args.NFE)
        del saved
    models = ("teacher", "student") if args.model == "both" else (args.model,)
    rows = []
    for benchmark in args.benchmarks:
        for model in models:
            nfe = args.NFE if model == "student" else args.teacher_nfe
            root = Path(args.outdir) / benchmark / f"{model}_nfe{nfe}"
            if root.exists() and any(root.iterdir()):
                raise FileExistsError(f"Output already exists: {root}; choose a fresh --outdir")
            root.mkdir(parents=True, exist_ok=True)
            with open(BENCHMARKS[benchmark], encoding="utf-8") as stream:
                experiment = yaml.safe_load(stream)
            experiment["paths"]["rootdir"] = str(root)
            experiment["experiment"]["seed"] = args.seed
            generation = experiment["generation"]
            generation["base"] = config["teacher"]
            generation["dataset"]["n_sample"] = args.samples
            generation["dataset"]["batch_size"] = 1
            if args.quick or args.fast_folding:
                experiment["evaluation"].setdefault("inverse_folding", {})["num_seq"] = 1
                if benchmark == "binderbench":
                    experiment["evaluation"]["folding"].update(num_models=1, num_recycles=1)
            if not args.quick:
                generation["dataset"].pop("selections", None)
            if benchmark == "rsvf":
                experiment["paths"]["dataset"] = "data/design/motif_scaffolding/rsvf"
                if args.quick:
                    generation["dataset"]["selections"] = "01_2"
            if benchmark == "unconditional" and not args.quick:
                generation["dataset"].update(min_length=100, max_length=300, length_step=100)
            if args.max_tasks is not None:
                if benchmark == "unconditional":
                    lengths = range(
                        generation["dataset"]["min_length"],
                        generation["dataset"]["max_length"] + 1,
                        generation["dataset"]["length_step"],
                    )
                    generation["dataset"]["max_length"] = list(lengths)[:args.max_tasks][-1]
                else:
                    problems_dir = Path(experiment["paths"]["dataset"]) / "problems"
                    problems = sorted(path.stem for path in problems_dir.glob("*.json"))
                    if not problems:
                        raise FileNotFoundError(f"No benchmark problems found in {problems_dir}")
                    generation["dataset"]["selections"] = ",".join(problems[:args.max_tasks])
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
            command = [sys.executable, str(Path(__file__).resolve()), "--config", args.config,
                       "--checkpoint", args.checkpoint, "--model", model, "--NFE", str(args.NFE),
                       "--teacher-nfe", str(args.teacher_nfe), "--student-solver", args.student_solver,
                       "--teacher-solver", args.teacher_solver,
                       "--teacher-schedule", args.teacher_schedule,
                       "--seed", str(args.seed),
                       "--accelerator", args.accelerator, "--worker-config", str(config_path)]
            subprocess.run(command, check=True)
            generated = summarize(root, model, benchmark, nfe)
            if not generated or any(row["generated"] == 0 for row in generated):
                raise RuntimeError(f"Generation produced no PDBs in {root}")
            if not args.generate_only:
                # Each stage has its own process, releasing CUDA before folding.
                base = [sys.executable, "-m", "genie3.cli", "evaluate", "-c", str(config_path)]
                subprocess.run(base, check=True)
                subprocess.run(base + ["--reduce"], check=True)
                for row in generated:
                    if not (Path(row["results"]) / "info.csv").is_file():
                        raise RuntimeError(f"Genie did not produce evaluation metrics in {row['results']}")
            stats = {"model": model, "NFE": nfe, "seed": args.seed, "benchmark": benchmark,
                     "checkpoint": args.checkpoint if model == "student" else config["teacher"]["checkpoint"],
                     "solver": f"pdd_fused_{args.student_solver}" if model == "student" else (
                         "uniform_euler" if args.teacher_solver == "euler" else f"{args.teacher_schedule}_ddim"
                     )}
            (root / "comparison.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
            rows.extend(summarize(root, model, benchmark, nfe))
    destination = Path(args.outdir)
    (destination / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    columns = sorted(set().union(*(row.keys() for row in rows)))
    with (destination / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
