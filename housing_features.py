import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]

class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, skew_threshold=1.0):
        self.skew_threshold = skew_threshold

    def _clean(self, X):
        return X.loc[:, FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("GeoAxis requires raw training targets")
        X = self._clean(X)
        self.log_cols_ = [c for c in FEATURES if X[c].min() >= 0 and X[c].skew() > self.skew_threshold]
        self.geo_medians_ = X[["Latitude", "Longitude"]].median()
        self.geo_ = LinearRegression().fit(X[["Latitude", "Longitude"]].fillna(self.geo_medians_), np.log1p(np.asarray(y)))
        self.feature_names_out_ = FEATURES + [c + "_log1p" for c in self.log_cols_] + ["GeoAxis", "Rooms_per_occupant", "Bedrooms_per_room", "MedInc_times_GeoAxis"]
        return self

    def transform(self, X):
        check_is_fitted(self, "geo_")
        X = self._clean(X)
        for c in self.log_cols_:
            X[c + "_log1p"] = np.log1p(X[c].where(X[c] >= 0))
        X["GeoAxis"] = self.geo_.predict(X[["Latitude", "Longitude"]].fillna(self.geo_medians_))
        X["Rooms_per_occupant"] = X["AveRooms"] / X["AveOccup"].replace(0, np.nan)
        X["Bedrooms_per_room"] = X["AveBedrms"] / X["AveRooms"].replace(0, np.nan)
        X["MedInc_times_GeoAxis"] = X["MedInc"] * X["GeoAxis"]
        return X[self.feature_names_out_].replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)
