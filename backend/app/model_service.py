from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT_DIR / "models"
METRICS_PATH = Path(__file__).resolve().parent / "metrics.json"


class InvalidSmiles(ValueError):
    pass


@dataclass(frozen=True)
class Endpoint:
    key: str
    model_file: str
    label: str
    short_label: str
    category: str
    task: str
    unit: str
    good_when: str
    description: str


ENDPOINTS: tuple[Endpoint, ...] = (
    Endpoint(
        key="hia",
        model_file="hia.pkl",
        label="Human Intestinal Absorption",
        short_label="HIA",
        category="Absorption",
        task="classification",
        unit="absorption probability",
        good_when="positive_high",
        description="Probability that the molecule is highly absorbed through the gut.",
    ),
    Endpoint(
        key="bbb",
        model_file="bbb.pkl",
        label="Blood-Brain Barrier",
        short_label="BBB",
        category="Distribution",
        task="classification",
        unit="penetration probability",
        good_when="positive_contextual",
        description="Likelihood of central nervous system exposure through BBB penetration.",
    ),
    Endpoint(
        key="cyp2d6",
        model_file="cyp2d6.pkl",
        label="CYP2D6 Inhibition",
        short_label="CYP2D6",
        category="Metabolism",
        task="classification",
        unit="inhibition probability",
        good_when="positive_low",
        description="Drug-drug interaction liability through CYP2D6 inhibition.",
    ),
    Endpoint(
        key="solubility",
        model_file="solubility.pkl",
        label="Aqueous Solubility",
        short_label="LogS",
        category="Absorption",
        task="regression",
        unit="log mol/L",
        good_when="greater_than:-4",
        description="Predicted water solubility on the AqSolDB logS scale.",
    ),
    Endpoint(
        key="vdss",
        model_file="vdss.pkl",
        label="Steady-State Volume",
        short_label="VDss",
        category="Distribution",
        task="regression",
        unit="L/kg",
        good_when="range:0.1:10",
        description="Predicted volume of distribution at steady state.",
    ),
)


EXAMPLES = [
    {"name": "Aspirin", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
    {"name": "Caffeine", "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"},
    {"name": "Ibuprofen", "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
    {"name": "Paracetamol", "smiles": "CC(=O)NC1=CC=C(O)C=C1"},
    {"name": "Warfarin", "smiles": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)c3ccccc3OC2=O"},
    {"name": "Ethanol", "smiles": "CCO"},
]


def _load_rdkit_stack() -> dict[str, Any]:
    try:
        import joblib
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
    except Exception as exc:  # pragma: no cover - depends on local chemistry stack
        return {"available": False, "error": str(exc)}

    RDLogger.DisableLog("rdApp.*")

    return {
        "available": True,
        "joblib": joblib,
        "Chem": Chem,
        "DataStructs": DataStructs,
        "AllChem": AllChem,
        "Crippen": Crippen,
        "Descriptors": Descriptors,
        "Lipinski": Lipinski,
        "rdMolDescriptors": rdMolDescriptors,
    }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ADMETService:
    def __init__(self) -> None:
        self.stack = _load_rdkit_stack()
        self.models: dict[str, Any] = {}
        self.mode = "fallback"
        self.load_error = self.stack.get("error", "")

        if self.stack.get("available"):
            try:
                joblib = self.stack["joblib"]
                self.models = {
                    endpoint.key: joblib.load(MODEL_DIR / endpoint.model_file)
                    for endpoint in ENDPOINTS
                }
                self.mode = "trained"
                self.load_error = ""
            except Exception as exc:  # pragma: no cover - depends on pickle env
                self.mode = "fallback"
                self.load_error = str(exc)

    @property
    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "source": "Mannatkathuria/SMILES_TO_ADMET",
            "fingerprint": "Morgan/ECFP radius=2, nBits=2048",
            "model_family": "XGBoost per-endpoint models",
            "loaded_endpoints": list(self.models.keys()),
            "warning": self.load_error if self.mode != "trained" else "",
        }

    def predict(self, smiles: str) -> dict[str, Any]:
        cleaned = smiles.strip()
        if not cleaned:
            raise InvalidSmiles("SMILES cannot be empty.")

        if self.mode == "trained":
            return self._predict_with_models(cleaned)

        return self._predict_with_fallback(cleaned)

    def _predict_with_models(self, smiles: str) -> dict[str, Any]:
        Chem = self.stack["Chem"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise InvalidSmiles("RDKit could not parse this SMILES string.")

        canonical = Chem.MolToSmiles(mol)
        x = self._fingerprint(mol)
        descriptors = self._descriptors_from_mol(mol)
        metrics = get_metrics().get("endpoints", {})

        cards = []
        for endpoint in ENDPOINTS:
            model = self.models[endpoint.key]
            endpoint_metrics = metrics.get(endpoint.key, {})
            if endpoint.task == "classification":
                probability = float(model.predict_proba(x)[0][1])
                cards.append(
                    self._classification_card(endpoint, probability, endpoint_metrics)
                )
            else:
                value = float(model.predict(x)[0])
                cards.append(self._regression_card(endpoint, value, endpoint_metrics))

        return self._payload(smiles, canonical, descriptors, cards)

    def _fingerprint(self, mol: Any) -> np.ndarray:
        AllChem = self.stack["AllChem"]
        DataStructs = self.stack["DataStructs"]
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        array = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fingerprint, array)
        return array.reshape(1, -1)

    def _descriptors_from_mol(self, mol: Any) -> dict[str, Any]:
        Crippen = self.stack["Crippen"]
        Descriptors = self.stack["Descriptors"]
        Lipinski = self.stack["Lipinski"]
        rd_mol = self.stack["rdMolDescriptors"]

        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        tpsa = float(rd_mol.CalcTPSA(mol))
        rotatable = int(Lipinski.NumRotatableBonds(mol))
        rings = int(rd_mol.CalcNumRings(mol))
        heavy = int(mol.GetNumHeavyAtoms())
        fsp3 = float(rd_mol.CalcFractionCSP3(mol))
        aromatic = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())

        violations = sum(
            [
                mw > 500,
                logp > 5,
                hbd > 5,
                hba > 10,
            ]
        )

        return {
            "molecular_weight": round(mw, 2),
            "logp": round(logp, 2),
            "tpsa": round(tpsa, 2),
            "h_donors": hbd,
            "h_acceptors": hba,
            "rotatable_bonds": rotatable,
            "rings": rings,
            "heavy_atoms": heavy,
            "aromatic_atoms": aromatic,
            "fraction_csp3": round(fsp3, 2),
            "lipinski_violations": violations,
        }

    def _classification_card(
        self, endpoint: Endpoint, probability: float, metric: dict[str, Any]
    ) -> dict[str, Any]:
        is_positive_class = probability >= 0.5
        if endpoint.key == "hia":
            verdict = "High absorption" if is_positive_class else "Low absorption"
            favorable = is_positive_class
        elif endpoint.key == "bbb":
            verdict = "Permeable" if is_positive_class else "Non-permeable"
            favorable = is_positive_class
        else:
            verdict = "Inhibitor" if is_positive_class else "Non-inhibitor"
            favorable = not is_positive_class

        return {
            "key": endpoint.key,
            "label": endpoint.label,
            "short_label": endpoint.short_label,
            "category": endpoint.category,
            "task": endpoint.task,
            "value": round(probability, 4),
            "display": f"{round(probability * 100):.0f}%",
            "unit": endpoint.unit,
            "score": round(probability * 100),
            "verdict": verdict,
            "favorable": favorable,
            "description": endpoint.description,
            "metric": metric,
        }

    def _regression_card(
        self, endpoint: Endpoint, value: float, metric: dict[str, Any]
    ) -> dict[str, Any]:
        if endpoint.key == "solubility":
            favorable = value > -4
            verdict = "Soluble" if favorable else "Poorly soluble"
            score = _clamp((value + 8) / 8.5 * 100, 0, 100)
            display = f"{value:.2f}"
        else:
            favorable = 0.1 <= value <= 10
            verdict = "Balanced exposure" if favorable else "Watch exposure"
            score = _clamp(100 - abs(math.log10(max(value, 0.001)) - 0.2) * 35, 0, 100)
            display = f"{value:.2f}"

        return {
            "key": endpoint.key,
            "label": endpoint.label,
            "short_label": endpoint.short_label,
            "category": endpoint.category,
            "task": endpoint.task,
            "value": round(value, 4),
            "display": display,
            "unit": endpoint.unit,
            "score": round(score),
            "verdict": verdict,
            "favorable": favorable,
            "description": endpoint.description,
            "metric": metric,
        }

    def _payload(
        self,
        smiles: str,
        canonical: str,
        descriptors: dict[str, Any],
        cards: list[dict[str, Any]],
    ) -> dict[str, Any]:
        favorable = sum(1 for card in cards if card["favorable"])
        interaction = next(card for card in cards if card["key"] == "cyp2d6")
        solubility = next(card for card in cards if card["key"] == "solubility")
        bbb = next(card for card in cards if card["key"] == "bbb")

        readiness = round(
            (
                favorable / len(cards) * 55
                + (100 - interaction["score"]) * 0.18
                + solubility["score"] * 0.14
                + bbb["score"] * 0.13
            )
        )

        return {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "smiles": smiles,
            "canonical_smiles": canonical,
            "model_status": self.status,
            "descriptors": descriptors,
            "endpoints": cards,
            "summary": {
                "favorable_endpoints": favorable,
                "endpoint_count": len(cards),
                "readiness_score": int(_clamp(readiness, 0, 100)),
                "headline": self._headline(cards),
            },
        }

    def _headline(self, cards: list[dict[str, Any]]) -> str:
        liabilities = [card["short_label"] for card in cards if not card["favorable"]]
        if not liabilities:
            return "Clean first-pass ADMET profile."
        if len(liabilities) == 1:
            return f"Primary watchpoint: {liabilities[0]}."
        return "Watchpoints: " + ", ".join(liabilities[:3]) + "."

    def _predict_with_fallback(self, smiles: str) -> dict[str, Any]:
        if not _simple_smiles_check(smiles):
            raise InvalidSmiles("This does not look like a valid SMILES string.")

        descriptors = _fallback_descriptors(smiles)
        heavy = max(descriptors["heavy_atoms"], 1)
        hetero = descriptors["hetero_atoms"]
        mw = descriptors["molecular_weight"]
        logp = descriptors["logp"]
        hbd = descriptors["h_donors"]
        aromatic_ratio = descriptors["aromatic_atoms"] / heavy

        hia = _clamp(0.92 - 0.028 * hbd - 0.0007 * max(0, mw - 400), 0.04, 0.99)
        bbb_raw = 0.7 + 0.23 * logp - 0.16 * hbd - 0.002 * (mw - 300)
        bbb = _clamp(1 / (1 + math.exp(-bbb_raw)), 0.02, 0.98)
        cyp_raw = -1.1 + 1.4 * aromatic_ratio + 0.18 * max(logp, 0) + 0.0014 * mw
        cyp = _clamp(1 / (1 + math.exp(-cyp_raw)), 0.02, 0.97)
        logs = _clamp(-0.85 * logp - 0.0045 * mw + 0.2 * hbd + 0.1, -8, 1.5)
        vdss = _clamp(0.35 + 0.6 * max(logp, 0) + 0.018 * heavy - 0.08 * hetero, 0.02, 20)

        metric = {"status": "not computed in fallback mode"}
        cards = [
            self._classification_card(ENDPOINTS[0], hia, metric),
            self._classification_card(ENDPOINTS[1], bbb, metric),
            self._classification_card(ENDPOINTS[2], cyp, metric),
            self._regression_card(ENDPOINTS[3], logs, metric),
            self._regression_card(ENDPOINTS[4], vdss, metric),
        ]
        return self._payload(smiles, smiles, descriptors, cards)


def _simple_smiles_check(smiles: str) -> bool:
    pattern = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$%/\\.:]+$")
    return (
        bool(smiles)
        and len(smiles) <= 300
        and bool(pattern.match(smiles))
        and smiles.count("(") == smiles.count(")")
        and smiles.count("[") == smiles.count("]")
        and bool(re.search(r"[BCNOFPSIbcnops]", smiles))
    )


def _fallback_descriptors(smiles: str) -> dict[str, Any]:
    atoms = re.findall(r"Cl|Br|[A-Z][a-z]?|[cnops]", smiles)
    heavy_atoms = sum(1 for atom in atoms if atom != "H")
    hetero_atoms = sum(1 for atom in atoms if atom.upper() in {"N", "O", "S", "P", "F", "CL", "BR", "I"})
    aromatic_atoms = sum(1 for atom in atoms if atom.islower())
    rings = len(re.findall(r"\d", smiles)) // 2
    h_donors = len(re.findall(r"[NOno]", smiles))
    h_acceptors = h_donors + len(re.findall(r"[Ss]", smiles))
    rotatable = max(0, heavy_atoms - rings * 5)
    logp = _clamp(0.28 * (heavy_atoms - hetero_atoms) - 0.38 * hetero_atoms + 0.8 * rings, -4, 7)
    mw = heavy_atoms * 12.5 + hetero_atoms * 4 + 20

    return {
        "molecular_weight": round(mw, 2),
        "logp": round(logp, 2),
        "tpsa": round(hetero_atoms * 18.5, 2),
        "h_donors": h_donors,
        "h_acceptors": h_acceptors,
        "rotatable_bonds": rotatable,
        "rings": rings,
        "heavy_atoms": heavy_atoms,
        "hetero_atoms": hetero_atoms,
        "aromatic_atoms": aromatic_atoms,
        "fraction_csp3": 0.0,
        "lipinski_violations": sum([mw > 500, logp > 5, h_donors > 5, h_acceptors > 10]),
    }


def get_metrics() -> dict[str, Any]:
    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    return {
        "status": "metrics_not_generated",
        "method": "Run `python backend/scripts/evaluate_models.py` after installing backend requirements.",
        "endpoints": {},
    }
