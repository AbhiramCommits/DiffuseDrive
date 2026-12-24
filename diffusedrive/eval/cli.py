"""Evaluation CLI."""

import argparse
import json
from pathlib import Path

from .harness import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=None, help="Checkpoint path; not needed for --model cv")
    parser.add_argument("--config", default="configs/small_cpu.yaml", help="Config path")
    parser.add_argument("--model", default=None, help="diffusion, bc, mixture, cv (default: config)")
    parser.add_argument("--K", type=int, default=6, help="Number of samples")
    parser.add_argument("--steps", type=int, default=50, help="Diffusion steps")
    parser.add_argument("--eta", type=float, default=0.0, help="0 = DDIM, 1 = DDPM")
    parser.add_argument("--no-time-position", action="store_true", help="see ModelConfig")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    results = evaluate(
        args.ckpt,
        args.config,
        K=args.K,
        num_steps=args.steps,
        model_name=args.model,
        eta=args.eta,
        time_position=not args.no_time_position,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    print(f"Saved results to {out_path}")
    for metric, vals in results.items():
        interval = f" [{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]" if "ci_low" in vals else ""
        print(f"  {metric}: {vals['mean']:.4f}{interval}")


if __name__ == "__main__":
    main()
