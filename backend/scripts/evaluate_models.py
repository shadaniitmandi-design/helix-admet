from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from xgboost import XGBClassifier, XGBRegressor


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_PATH = ROOT_DIR / "backend" / "app" / "metrics.json"

RDLogger.DisableLog("rdApp.*")


ENDPOINTS = {
    "hia": {
        "dataset": "hia.tab",
        "model": "hia.pkl",
        "label": "Human Intestinal Absorption",
        "task": "classification",
        "category": "Absorption",
    },
    "bbb": {
        "dataset": "bbb.tab",
        "model": "bbb.pkl",
        "label": "Blood-Brain Barrier",
        "task": "classification",
        "category": "Distribution",
    },
    "cyp2d6": {
        "dataset": "cyp2d6.tab",
        "model": "cyp2d6.pkl",
        "label": "CYP2D6 Inhibition",
        "task": "classification",
        "category": "Metabolism",
    },
    "solubility": {
        "dataset": "solubility.tab",
        "model": "solubility.pkl",
        "label": "Aqueous Solubility",
        "task": "regression",
        "category": "Absorption",
    },
    "vdss": {
        "dataset": "vdss.tab",
        "model": "vdss.pkl",
        "label": "Steady-State Volume",
        "task": "regression",
        "category": "Distribution",
    },
}


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    smiles_col = next(col for col in ["Drug", "SMILES", "smiles", "Molecule"] if col in frame)
    target_col = next(col for col in ["Y", "y", "Label", "Target", "target"] if col in frame)
    frame = frame.rename(columns={smiles_col: "smiles", target_col: "target"})
    frame = frame[["smiles", "target"]].dropna()
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce")
    frame = frame.dropna().drop_duplicates("smiles").reset_index(drop=True)
    valid = frame["smiles"].map(lambda smiles: Chem.MolFromSmiles(smiles) is not None)
    return frame.loc[valid].reset_index(drop=True)


def scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles

    for bond in mol.GetBonds():
        bond.SetStereo(Chem.BondStereo.STEREONONE)

    try:
        value = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return value or Chem.MolToSmiles(mol, isomericSmiles=False)
    except RuntimeError:
        return Chem.MolToSmiles(mol, isomericSmiles=False)


def scaffold_split(
    frame: pd.DataFrame,
    task: str,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.copy()
    frame["scaffold"] = frame["smiles"].map(scaffold)

    groups: dict[str, list[int]] = {}
    for idx, value in enumerate(frame["scaffold"]):
        groups.setdefault(value, []).append(idx)

    grouped = sorted(groups.values(), key=len, reverse=True)
    test_target = max(1, int(len(frame) * (1 - train_ratio)))

    if task == "classification":
        total_positive = float(frame["target"].sum())
        total_ratio = total_positive / len(frame)
        test_indices = []

        for group in grouped:
            if len(test_indices) >= test_target:
                break

            candidate = test_indices + group
            y_candidate = frame.iloc[candidate]["target"]
            if y_candidate.nunique() < 2 and len(candidate) < test_target:
                test_indices = candidate
                continue

            ratio = float(y_candidate.mean())
            current_ratio = (
                float(frame.iloc[test_indices]["target"].mean())
                if test_indices
                else math.inf
            )
            if (
                not test_indices
                or abs(ratio - total_ratio) <= abs(current_ratio - total_ratio) + 0.08
                or len(test_indices) < test_target * 0.75
            ):
                test_indices = candidate

        if frame.iloc[test_indices]["target"].nunique() < 2:
            test_indices = []
            for group in sorted(
                grouped,
                key=lambda items: abs(float(frame.iloc[items]["target"].mean()) - total_ratio),
            ):
                test_indices.extend(group)
                if len(test_indices) >= test_target and frame.iloc[test_indices]["target"].nunique() == 2:
                    break

        test_set = set(test_indices)
        train_indices = [idx for idx in range(len(frame)) if idx not in test_set]
    else:
        test_indices = []
        for group in grouped:
            if len(test_indices) + len(group) <= test_target or not test_indices:
                test_indices.extend(group)
            if len(test_indices) >= test_target:
                break

        test_set = set(test_indices)
        train_indices = [idx for idx in range(len(frame)) if idx not in test_set]

    train = frame.iloc[train_indices].copy()
    test = frame.iloc[test_indices].copy()
    overlap = set(train["scaffold"]) & set(test["scaffold"])
    if overlap:
        raise RuntimeError(f"Scaffold leakage detected: {len(overlap)} overlapping scaffolds")

    return train, test


def fingerprint(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    array = np.zeros((2048,), dtype=np.int8)
    ConvertToNumpyArray(bitvect, array)
    return array


def features(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([fingerprint(smiles) for smiles in frame["smiles"]])
    y = frame["target"].to_numpy()
    return x, y


def train_model(x_train: np.ndarray, y_train: np.ndarray, task: str):
    if task == "classification":
        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
    else:
        model = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
        )

    model.fit(x_train, y_train)
    return model


def evaluate_endpoint(key: str, config: dict) -> dict:
    frame = load_data(DATA_DIR / config["dataset"])
    train, test = scaffold_split(frame, task=config["task"])
    x_train, y_train = features(train)
    x_test, y_test = features(test)
    model = train_model(x_train, y_train, config["task"])
    joblib.dump(model, MODEL_DIR / config["model"])

    if config["task"] == "classification":
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "auprc": round(float(average_precision_score(y_test, probabilities)), 4),
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        }
    else:
        predictions = model.predict(x_test)
        metrics = {
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4),
            "r2": round(float(r2_score(y_test, predictions)), 4),
        }

    return {
        "key": key,
        "label": config["label"],
        "category": config["category"],
        "task": config["task"],
        "dataset_rows": int(len(frame)),
        "train_molecules": int(len(train)),
        "test_molecules": int(len(test)),
        "train_scaffolds": int(train["scaffold"].nunique()),
        "test_scaffolds": int(test["scaffold"].nunique()),
        "scaffold_overlap": int(len(set(train["scaffold"]) & set(test["scaffold"]))),
        **metrics,
    }


def main() -> None:
    endpoints = {
        key: evaluate_endpoint(key, config)
        for key, config in ENDPOINTS.items()
    }
    payload = {
        "status": "generated",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "Held-out scaffold split, Morgan fingerprint radius=2 nBits=2048, shipped XGBoost models.",
        "split": {"type": "scaffold", "train_ratio": 0.8, "leakage_policy": "zero shared Murcko scaffolds"},
        "endpoints": endpoints,
    }
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")
    for item in endpoints.values():
        print(item)


if __name__ == "__main__":
    main()
