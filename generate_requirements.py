import json
from pathlib import Path

config = json.loads(
    Path("artifacts/config.json").read_text()
)

versions = config["versions"]

requirements = [
    f"numpy=={versions['numpy']}",
    f"pandas=={versions['pandas']}",
    f"scikit-learn=={versions['sklearn']}",
    f"tensorflow=={versions['tensorflow']}",
    f"joblib=={versions['joblib']}",
    "matplotlib",
    "seaborn",
    "ipykernel"
]

Path("requirements.txt").write_text(
    "\n".join(requirements) + "\n"
)

print("requirements.txt generated successfully")