import os
import joblib
import numpy as np

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import ConvertToNumpyArray


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)


models = {
    "HIA": joblib.load(
        os.path.join(MODEL_DIR, "hia.pkl")
    ),
    "BBB": joblib.load(
        os.path.join(MODEL_DIR, "bbb.pkl")
    ),
    "CYP2D6": joblib.load(
        os.path.join(MODEL_DIR, "cyp2d6.pkl")
    ),
    "Solubility": joblib.load(
        os.path.join(MODEL_DIR, "solubility.pkl")
    ),
    "VDss": joblib.load(
        os.path.join(MODEL_DIR, "vdss.pkl")
    )
}


def smiles_to_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES string")

    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048
    )

    array = np.zeros(
        2048,
        dtype=np.int8
    )

    ConvertToNumpyArray(
        fingerprint,
        array
    )

    return array.reshape(1, -1)


def predict_admet(smiles):
    X = smiles_to_fingerprint(smiles)

    results = {}

    hia_probability = (
        models["HIA"]
        .predict_proba(X)[0][1]
    )

    results["HIA"] = {
        "prediction": (
            "High Absorption"
            if hia_probability >= 0.5
            else "Low Absorption"
        ),
        "probability": round(
            float(hia_probability),
            4
        )
    }

    bbb_probability = (
        models["BBB"]
        .predict_proba(X)[0][1]
    )

    results["BBB"] = {
        "prediction": (
            "BBB Permeable"
            if bbb_probability >= 0.5
            else "BBB Non-Permeable"
        ),
        "probability": round(
            float(bbb_probability),
            4
        )
    }

    cyp_probability = (
        models["CYP2D6"]
        .predict_proba(X)[0][1]
    )

    results["CYP2D6"] = {
        "prediction": (
            "CYP2D6 Inhibitor"
            if cyp_probability >= 0.5
            else "CYP2D6 Non-Inhibitor"
        ),
        "probability": round(
            float(cyp_probability),
            4
        )
    }

    solubility_prediction = (
        models["Solubility"]
        .predict(X)[0]
    )

    results["Solubility"] = {
        "predicted_logS": round(
            float(solubility_prediction),
            4
        )
    }

    vdss_prediction = (
        models["VDss"]
        .predict(X)[0]
    )

    results["VDss"] = {
        "predicted_value": round(
            float(vdss_prediction),
            4
        )
    }

    return results


if __name__ == "__main__":
    test_smiles = "CCO"
    results = predict_admet(test_smiles)

    print(f"\nSMILES: {test_smiles}")
    print("\nPredictions:")

    for endpoint, result in results.items():
        print(f"{endpoint}: {result}")