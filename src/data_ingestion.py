
from pathlib import Path
from sklearn.datasets import fetch_california_housing


RAW_DATA_PATH = Path("data/raw/california_housing.csv")


def load_data():

    housing = fetch_california_housing(as_frame=True)

    df = housing.frame.copy()

    return df


def save_data(df, path):

    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, index=False)

    print(f"Data saved to {path}")
    print(f"Dataset shape: {df.shape}")


def main():

    df = load_data()

    save_data(df, RAW_DATA_PATH)


if __name__ == "__main__":
    main()
