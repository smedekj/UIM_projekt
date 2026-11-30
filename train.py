from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import matthews_corrcoef
from sklearn.pipeline import Pipeline

from preprocessing import QuantileClipper
from utils import matice_zamen, mcc



SLOZKA = Path(__file__).resolve().parent
DATA_PATH = SLOZKA / "data" / "train.csv"
MODEL_PATH = SLOZKA / "models" / "model.joblib"
TARGET_COLUMN = "target"

features = [
    "doba_sledovani",
    "ejekcni_frakce",
    "kreatinin_serum",
    "sodik_serum",
    "vek",
]


def build_model() -> Pipeline:
    """
    Vytvoří model, který nejdříve vybere příznaky, imputuje chybějící hodnoty mediánem, ořízne odlehlé hodnoty a nakonec použije algoritmus Random Forest.
    """

    preprocessor = ColumnTransformer(
        [(
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clipper", QuantileClipper(lower=0.01, upper=0.99)),
            ]),
            features,
        )],
        remainder="drop"
    )
    model =  Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features=0.5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    return model


def main() -> None:
    '''
    Načte data, otestuje model pomocí křížové validace model, natrénuje finální model a nakonec ho uloží.
    '''

    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=[TARGET_COLUMN])
    X = data.drop(columns=[TARGET_COLUMN])
    Y = data[TARGET_COLUMN].astype(int).to_numpy()

    # Křížová validace (trénink 4/5, test 1/5)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

    print("Křížová validace (trénink 4/5, test 1/5)")
    scores = []
    for train, test in cv.split(X, Y):
        model = build_model().fit(X.iloc[train], Y[train])
        predictions = model.predict(X.iloc[test])

        mc = matthews_corrcoef(Y[test], predictions)
        scores.append(mc)

        print(f"MCC = {mc:.4f}")
    print(f"MCC průměr = {np.mean(scores):.4f}  (sd {np.std(scores):.4f}, {len(scores)} foldů)")

    # Trénink na 4/5, test na celé sadě
    train, _ = next(StratifiedKFold(5, shuffle=True, random_state=42).split(X, Y))
    model = build_model()
    model.fit(X.iloc[train], Y[train])
    prediction = model.predict(X)
    print("\nTrénink na 4/5, test na celé sadě")
    print(f"MCC = {mcc(*matice_zamen(Y, prediction)):.4f}")

    # Finální model na všech datech
    final_model = build_model().fit(X, Y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"\nFinální model uložen do: {MODEL_PATH}")



if __name__ == "__main__":
    main()
