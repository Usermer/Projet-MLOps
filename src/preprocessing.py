
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.data_validation import validate_data
from src.housing_features import HousingFeatureEngineer


SEED = 42
DATA_PATH = "data/raw/california_housing.csv"
TARGET = "MedHouseVal"

def load_dataset(path=DATA_PATH):

    df = pd.read_csv(path)

    validate_data(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y


def split_data(X, y, seed=SEED):

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=seed
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev,
        test_size=0.2,
        random_state=seed
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor():

    return Pipeline([
        ("features", HousingFeatureEngineer()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

if __name__ == "__main__":

    X, y = load_dataset()

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    preprocessor = make_preprocessor()

    A = preprocessor.fit_transform(X_train, y_train)
    B = preprocessor.transform(X_val)
    C = preprocessor.transform(X_test)

    print("Original features:", X_train.shape[1])
    print("Generated features:", A.shape[1])

    print("Train:", A.shape)
    print("Validation:", B.shape)
    print("Test:", C.shape)
