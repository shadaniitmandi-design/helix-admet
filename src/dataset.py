import os
import pandas as pd

from tdc.single_pred import ADME


DATA_DIR = os.path.join(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
    "data"
)

os.makedirs(
    DATA_DIR,
    exist_ok=True
)


datasets = {
    "hia": "HIA_Hou",
    "bbb": "BBB_Martins",
    "cyp2d6": "CYP2D6_Veith",
    "solubility": "Solubility_AqSolDB",
    "vdss": "VDss_Lombardo"
}


for output_name, dataset_name in datasets.items():
    print(
        f"\n{'=' * 40}"
    )
    print(
        f"Downloading: {dataset_name}"
    )
    print(
        f"{'=' * 40}"
    )

    try:
        dataset = ADME(
            name=dataset_name
        )

        df = dataset.get_data()

        print(
            "\nOriginal columns:",
            df.columns.tolist()
        )

        print(
            "Shape:",
            df.shape
        )

        print(
            "\nFirst rows:"
        )

        print(
            df.head()
        )

        smiles_column = next(
            (
                column
                for column in df.columns
                if column.lower()
                in [
                    "drug",
                    "smiles",
                    "molecule"
                ]
            ),
            None
        )

        if smiles_column is None:
            raise ValueError(
                f"Could not find SMILES column "
                f"in {dataset_name}"
            )

        target_column = next(
            (
                column
                for column in df.columns
                if column.lower()
                in [
                    "y",
                    "label",
                    "target"
                ]
            ),
            None
        )

        if target_column is None:
            raise ValueError(
                f"Could not find target column "
                f"in {dataset_name}"
            )

        output_df = pd.DataFrame({
            "Drug_ID": df.index.astype(str),
            "Drug": df[smiles_column],
            "Y": df[target_column]
        })

        output_path = os.path.join(
            DATA_DIR,
            f"{output_name}.tab"
        )

        output_df.to_csv(
            output_path,
            sep="\t",
            index=False
        )

        print(
            "\nSaved successfully:"
        )

        print(
            output_path
        )

        print(
            "Rows:",
            len(output_df)
        )

    except Exception as e:
        print(
            f"\nERROR downloading "
            f"{dataset_name}"
        )

        print(
            str(e)
        )