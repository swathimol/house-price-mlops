import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data/houses.csv")
print("Training on", len(df), "houses")
X = df[["sqft", "bedrooms", "age", "location"]]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# one-hot encode 'location'; leave the number columns as they are
prep = ColumnTransformer(
    [("onehot", OneHotEncoder(handle_unknown="ignore"), ["location"])],
    remainder="passthrough",
)

# two models, each with a few hyperparameters to try
candidates = {
    "ridge": (Ridge(), {"model__alpha": [0.1, 1, 10]}),
    "random_forest": (RandomForestRegressor(random_state=42),
                      {"model__n_estimators": [50, 100], "model__max_depth": [6, 12]}),
}

best_score, best_model, best_name = -1, None, None
for name, (model, grid) in candidates.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    search = GridSearchCV(pipe, grid, cv=3, scoring="r2")
    search.fit(X_train, y_train)
    print(name, "score:", round(search.best_score_, 4), search.best_params_)
    if search.best_score_ > best_score:
        best_score, best_model, best_name = search.best_score_, search.best_estimator_, name

joblib.dump(best_model, "model/model.joblib")
pd.concat([X_test, y_test], axis=1).to_csv("model/test_set.csv", index=False)
print("Winner:", best_name, "-> saved model/model.joblib")
