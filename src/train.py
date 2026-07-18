import os
import sys
import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import ConvertToNumpyArray

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    mean_squared_error,
    r2_score
)

from xgboost import XGBClassifier, XGBRegressor


def load_data(path):
    df = pd.read_csv(
        path,
        sep="\t"
    )

    print("\nDataset:", path)
    print(
        "Original columns:",
        df.columns.tolist()
    )
    print(
        "Shape:",
        df.shape
    )

    possible_smiles_columns = [
        "Drug",
        "SMILES",
        "smiles",
        "Molecule",
        "molecule",
        "X"
    ]

    smiles_col = next(
        (
            col
            for col in possible_smiles_columns
            if col in df.columns
        ),
        None
    )

    possible_target_columns = [
        "Y",
        "y",
        "Label",
        "label",
        "Target",
        "target"
    ]

    target_col = next(
        (
            col
            for col in possible_target_columns
            if col in df.columns
        ),
        None
    )

    if smiles_col is None:
        raise ValueError(
            "Could not find SMILES column.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if target_col is None:
        raise ValueError(
            "Could not find target column.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.rename(
        columns={
            smiles_col: "smiles",
            target_col: "target"
        }
    )

    df = df[
        [
            "smiles",
            "target"
        ]
    ]

    print(
        "Using SMILES column:",
        smiles_col
    )
    print(
        "Using target column:",
        target_col
    )
    print(
        "Original dataset:",
        len(df)
    )

    return df


def clean_data(df):
    valid_rows = []

    for idx, row in df.iterrows():
        smiles = row["smiles"]
        mol = Chem.MolFromSmiles(smiles)

        if mol is not None:
            valid_rows.append(idx)

    df = df.loc[
        valid_rows
    ].copy()

    df = df.dropna(
        subset=["target"]
    )

    df = df.drop_duplicates(
        subset=["smiles"]
    )

    df = df.reset_index(
        drop=True
    )

    print(
        "After cleaning:",
        len(df)
    )

    return df


def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(
        smiles
    )

    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol
    )


def scaffold_split(
    df,
    train_ratio=0.8
):
    df = df.copy()

    df["scaffold"] = df[
        "smiles"
    ].apply(
        get_scaffold
    )

    scaffold_groups = {}

    for idx, scaffold in enumerate(
        df["scaffold"]
    ):
        if scaffold not in scaffold_groups:
            scaffold_groups[scaffold] = []

        scaffold_groups[scaffold].append(
            idx
        )

    scaffold_sets = sorted(
        scaffold_groups.values(),
        key=len,
        reverse=True
    )

    train_indices = []
    test_indices = []

    train_size = int(
        len(df) * train_ratio
    )

    for group in scaffold_sets:
        if (
            len(train_indices) + len(group)
            <= train_size
        ):
            train_indices.extend(
                group
            )
        else:
            test_indices.extend(
                group
            )

    train_df = df.iloc[
        train_indices
    ].copy()

    test_df = df.iloc[
        test_indices
    ].copy()

    print(
        "Train molecules:",
        len(train_df)
    )
    print(
        "Test molecules:",
        len(test_df)
    )
    print(
        "Train scaffolds:",
        train_df["scaffold"].nunique()
    )
    print(
        "Test scaffolds:",
        test_df["scaffold"].nunique()
    )

    train_scaffolds = set(
        train_df["scaffold"]
    )

    test_scaffolds = set(
        test_df["scaffold"]
    )

    overlap = (
        train_scaffolds
        &
        test_scaffolds
    )

    print(
        "Scaffold overlap:",
        len(overlap)
    )

    if overlap:
        raise ValueError(
            "Scaffold leakage detected!"
        )

    return train_df, test_df


def smiles_to_fingerprint(smiles):
    mol = Chem.MolFromSmiles(
        smiles
    )

    fingerprint = (
        AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=2,
            nBits=2048
        )
    )

    array = np.zeros(
        2048,
        dtype=np.int8
    )

    ConvertToNumpyArray(
        fingerprint,
        array
    )

    return array


def create_features(df):
    X = np.array([
        smiles_to_fingerprint(smiles)
        for smiles in df["smiles"]
    ])

    y = df[
        "target"
    ].values

    return X, y


def train_model(
    X_train,
    y_train,
    task_type
):
    if task_type == "classification":
        print(
            "Using XGBoost Classifier"
        )

        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42
        )

    elif task_type == "regression":
        print(
            "Using XGBoost Regressor"
        )

        model = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42
        )

    else:
        raise ValueError(
            "Invalid task_type. "
            "Use 'classification' "
            "or 'regression'."
        )

    model.fit(
        X_train,
        y_train
    )

    return model


def evaluate(
    model,
    X_test,
    y_test,
    task_type
):
    predictions = model.predict(
        X_test
    )

    print(
        "\n=============================="
    )

    if task_type == "classification":
        probabilities = (
            model.predict_proba(
                X_test
            )[:, 1]
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        auprc = average_precision_score(
            y_test,
            probabilities
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print(
            "Task: Classification"
        )
        print(
            "ROC-AUC:",
            round(
                roc_auc,
                4
            )
        )
        print(
            "AUPRC:",
            round(
                auprc,
                4
            )
        )
        print(
            "Accuracy:",
            round(
                accuracy,
                4
            )
        )

    elif task_type == "regression":
        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        print(
            "Task: Regression"
        )
        print(
            "RMSE:",
            round(
                rmse,
                4
            )
        )
        print(
            "R²:",
            round(
                r2,
                4
            )
        )

    print(
        "==============================\n"
    )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(
            "Usage:"
        )

        print(
            "python train.py "
            "<dataset_path> "
            "<model_name> "
            "<task_type>"
        )

        print(
            "\nExamples:"
        )

        print(
            "Classification:"
        )

        print(
            "python train.py "
            "data/hia_hou.tab "
            "hia "
            "classification"
        )

        print(
            "\nRegression:"
        )

        print(
            "python train.py "
            "data/solubility.tab "
            "solubility "
            "regression"
        )

        sys.exit(1)

    dataset_path = sys.argv[1]
    model_name = sys.argv[2]
    task_type = sys.argv[3]

    df = load_data(
        dataset_path
    )

    df = clean_data(
        df
    )

    train_df, test_df = scaffold_split(
        df
    )

    print(
        "\nGenerating Morgan fingerprints..."
    )

    X_train, y_train = create_features(
        train_df
    )

    X_test, y_test = create_features(
        test_df
    )

    print(
        "X_train shape:",
        X_train.shape
    )

    print(
        "X_test shape:",
        X_test.shape
    )

    print(
        "\nTraining model..."
    )

    model = train_model(
        X_train,
        y_train,
        task_type
    )

    evaluate(
        model,
        X_test,
        y_test,
        task_type
    )

    base_dir = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    model_dir = os.path.join(
        base_dir,
        "models"
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    model_path = os.path.join(
        model_dir,
        f"{model_name}.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        "Model saved to:",
        model_path
    )