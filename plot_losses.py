#!/usr/bin/env python3
"""Plot existing per-role epoch reports without loading a model or training data."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", help="Default: RUN/plots/role_losses.png")
    args = parser.parse_args()
    run = Path(args.run_dir).expanduser()
    rows = [json.loads(p.read_text()) for p in sorted((run / "history").glob("epoch_*.json"))]
    if not rows:
        raise SystemExit(f"No completed epoch reports in {run / 'history'}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    roles = ("object", "gripper", "context_object", "support_surface")
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(4, 3, figsize=(16, 14), squeeze=False)
    for i, role in enumerate(roles):
        for label, values in (("Training", [r.get("train_loss_details", {}) for r in rows]),
                              ("Validation", [r.get("validation", {}).get("loss", {}) for r in rows])):
            for j, key in enumerate(("position", "total_contribution")):
                y = [v.get("roles", {}).get(role, {}).get(key) for v in values]
                axes[i, j].plot(epochs, [float("nan") if v is None else v for v in y], label=label)
        for key, style in (("ade_mm", "-"), ("fde_mm", "-"),
                           ("stationary_ade_mm", "--"), ("stationary_fde_mm", "--")):
            y = [r.get("validation", {}).get("roles", {}).get(role, {}).get(key) for r in rows]
            axes[i, 2].plot(epochs, [float("nan") if v is None else v for v in y], style, label=key)
        for j, title in enumerate(("Normalized position error", "Contribution to total loss", "Validation error (mm)")):
            axes[i, j].set(title=role.replace("_", " ").title() + " | " + title, xlabel="Completed epoch")
            axes[i, j].grid(alpha=.2)
            axes[i, j].legend(fontsize=8)
    fig.tight_layout()
    out = Path(args.output).expanduser() if args.output else run / "plots" / "role_losses.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(out.resolve())


if __name__ == "__main__":
    main()
