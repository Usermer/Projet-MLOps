
def validate_model(results):

    thresholds = {
        "MAE": 0.35,
        "RMSE": 0.50,
        "R2": 0.80
    }

    checks = {
        "MAE": results["MAE"] <= thresholds["MAE"],

        "RMSE": results["RMSE"] <= thresholds["RMSE"],

        "R2": results["R2"] >= thresholds["R2"]
    }

    for metric, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"{metric}: {status}")

    return all(checks.values())
