import sys
import joblib
import pandas as pd
from sklearn.metrics import r2_score

model = joblib.load("model/model.joblib")
test = pd.read_csv("model/test_set.csv")

r2 = r2_score(test["price"], model.predict(test.drop(columns="price")))
print("R2 on test data:", round(r2, 3))

if r2 < 0.90:
    sys.exit("FAILED: model is not good enough")
print("PASSED: model is good enough")
