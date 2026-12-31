"""Write matched Genie/DDIM, flow teacher, and PDD student experiments."""

import argparse
import copy
from pathlib import Path

import yaml


TEMPLATES = {
    "unconditional": "examples/unconditional/experiment.yaml",
    "motif": "examples/motif_scaffolding/experiment.yaml",
    "binder": "examples/binder_design/experiment.yaml",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="results/pdd/comparison_configs")
    parser.add_argument("--results-root", default="results/pdd/comparison")
    parser.add_argument("--student-checkpoint", default="runs/distillation/student.pt")
    parser.add_argument("--n-sample", type=int, default=None)
    parser.add_argument("--full", action="store_true",
                        help="Use all motif and binder problems")
    parser.add_argument("--n-grid", type=int, default=100)
    parser.add_argument("--student-nfe", type=int, default=10)
    parser.add_argument("--student-heads", type=int, default=10)
    args = parser.parse_args()
    if args.n_grid % args.student_nfe or args.n_grid // args.student_nfe > args.student_heads:
        raise ValueError("N must divide by student NFE and N/NFE <= heads")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for benchmark, template in TEMPLATES.items():
        base = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
        if args.n_sample is not None:
            base["generation"]["dataset"]["n_sample"] = args.n_sample
        if args.full and benchmark != "unconditional":
            base["generation"]["dataset"].pop("selections", None)
        for model, nfe in (("genie_ddim", args.n_grid),
                           ("genie_ddim", args.student_nfe),
                           ("flow_teacher", args.n_grid),
                           ("flow_teacher", args.student_nfe),
                           ("student", args.student_nfe)):
            config = copy.deepcopy(base)
            name = f"{benchmark}_{model}_{nfe}"
            config["experiment"]["name"] = name
            config["paths"]["rootdir"] = f"{args.results_root}/{name}"
            generation = config["generation"]
            if model == "genie_ddim":
                generation["sampler"]["name"] = "ddim"
                generation["sampler"]["sampler"]["n_sample_step"] = nfe
            else:
                generation["base"] = {
                    "config": "pretrained/v1/config.yaml",
                    "checkpoint": ("pretrained/v1/checkpoints/step=600000.ckpt"
                                   if model == "flow_teacher" else
                                   args.student_checkpoint),
                }
                generation["sampler"] = {
                    "name": "flow" if model == "flow_teacher" else "pdd",
                    "sampler": {
                        "n_grid": args.n_grid,
                        "nfe": nfe,
                        "predict_sequence": benchmark != "binder",
                    },
                }
                if model == "student":
                    generation["sampler"]["sampler"]["l_max"] = args.student_heads
            (outdir / f"{name}.yaml").write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                encoding="utf-8")
            print(outdir / f"{name}.yaml")


if __name__ == "__main__":
    main()
