"""Static AST & structural verification that ground truth is strictly quarantined.

Runs with Python standard library only (no PyTorch or GPU required).
Checks:
1. Training pipeline modules (`model.py`, `verifiers.py`, `train.py`, `loop.py`) never import
   `eval_oracle` or `load_split_only_for_oracle`, and never import banned SSL / pretrained libraries.
2. `UnlabelledPool` dataclass has NO `labels` / `targets` field.
3. No `pretrained=True` or `weights=` pretrained model calls anywhere in the repo.
4. `configs.py` satisfies all core experiment invariants (3 seeds, E4 single-variable 3-setting sweep).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN_MODULES = ("model.py", "verifiers.py", "train.py", "loop.py")
ALL_MODULES = ("configs.py", "data.py", "model.py", "verifiers.py", "train.py", "loop.py", "eval_oracle.py", "analyze.py", "run.py")
FORBIDDEN_IMPORTS_IN_TRAIN = {
    "eval_oracle",
    "load_split_only_for_oracle",
    "sklearn",
    "timm",
    "lightly",
    "pytorch_lightning",
    "lightning",
    "usb",
    "semilearn",
    "fastai",
}
FORBIDDEN_NAME_REFS_IN_TRAIN = {
    "load_split_only_for_oracle",
    "y_test",
    "y_u",
    "y_unlabelled",
    "test_loader",
    "oracle_eval",
}


def check_syntax_all() -> None:
    for fname in ALL_MODULES:
        src = (ROOT / fname).read_text(encoding="utf-8")
        ast.parse(src, filename=fname)
    print("[PASS] All Python modules parse cleanly.")


def check_train_quarantine() -> None:
    for fname in TRAIN_MODULES:
        src = (ROOT / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS_IN_TRAIN, f"{fname}: forbidden import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                assert mod not in FORBIDDEN_IMPORTS_IN_TRAIN, f"{fname}: forbidden import from {node.module}"
                for alias in node.names:
                    assert alias.name not in FORBIDDEN_IMPORTS_IN_TRAIN, f"{fname}: forbidden imported symbol {alias.name}"
            elif isinstance(node, ast.Name):
                assert node.id not in FORBIDDEN_NAME_REFS_IN_TRAIN, f"{fname}: forbidden reference {node.id}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in {"targets", "labels"} or fname == "train.py", (
                    f"{fname}: unexpected .{node.attr} access (check quarantine!)"
                )
    print("[PASS] Training loop modules are strictly quarantined from withheld labels & SSL libraries.")


def check_unlabelled_pool_fields() -> None:
    src = (ROOT / "data.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="data.py")
    found = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnlabelledPool":
            found = True
            fields = [
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            ]
            for bad in ("labels", "targets", "y", "y_true", "y_u"):
                assert bad not in fields, f"UnlabelledPool must NOT contain field {bad!r} (got {fields})"
            assert "images" in fields and "indices" in fields
    assert found, "UnlabelledPool class not found in data.py"
    print("[PASS] UnlabelledPool contains no ground-truth label fields.")


def check_no_pretrained_weights() -> None:
    for fname in ALL_MODULES:
        src = (ROOT / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "pretrained":
                        if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            raise AssertionError(f"{fname}: pretrained=True is forbidden!")
                    if kw.arg == "weights":
                        # Allow our own model weight_mode/weights kwargs only if not torchvision pretrained enums
                        if isinstance(kw.value, ast.Attribute) and "Weights" in kw.value.attr:
                            raise AssertionError(f"{fname}: pretrained weights enum {kw.value.attr} is forbidden!")
    print("[PASS] Zero pretrained weights usage detected.")


def check_configs_invariants() -> None:
    import configs

    assert len(configs.SEEDS) == 3, f"Expected 3 seeds, got {configs.SEEDS}"
    reg = configs.build_experiments()
    for required in ("E0", "E1", "E2", "E2+", "E3", "E3b", "E4_tau005", "E4_tau050", "E4_tau090", "E5"):
        assert required in reg, f"Missing required experiment {required}"

    # Verify E4 changes EXACTLY ONE variable (threshold) across 3 settings
    e4_low = reg["E4_tau005"]
    e4_mid = reg[reg["E4_tau050"].alias_of]
    e4_hi = reg["E4_tau090"]
    assert (e4_low.threshold, e4_mid.threshold, e4_hi.threshold) == (0.05, 0.50, 0.90)
    for field_name in (
        "ensemble_size",
        "tta_views",
        "verifier",
        "target_mode",
        "weight_mode",
        "mixup_alpha",
        "use_ema",
        "use_oof_temp",
        "lambda_u",
        "batch_real",
        "batch_pseudo",
        "drop_real_after_r0",
    ):
        assert getattr(e4_low, field_name) == getattr(e4_mid, field_name) == getattr(e4_hi, field_name), (
            f"E4 sweep must hold {field_name} fixed!"
        )
    # Confirm tier ordering places controls AFTER E2+
    full = [e.exp_id for e in configs.select_tier("full")]
    assert full.index("E2+") < full.index("E3")
    assert full.index("E2+") < full.index("E3b")
    print("[PASS] Experiment configs satisfy 3-seed, control, and E4 1-variable invariants.")


def check_notebook_json() -> None:
    nb_path = ROOT / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    print(f"[PASS] colab_runner.ipynb is valid nbformat v4 ({len(nb['cells'])} cells).")


if __name__ == "__main__":
    check_syntax_all()
    check_train_quarantine()
    check_unlabelled_pool_fields()
    check_no_pretrained_weights()
    check_configs_invariants()
    check_notebook_json()
    print("\nALL QUARANTINE & STATIC CHECKS PASSED.")
