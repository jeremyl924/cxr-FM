import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score

train = np.load("splits/train.npz", allow_pickle=True)
test = np.load("splits/test.npz", allow_pickle=True)

X_train = train["embeddings"].reshape(len(train["embeddings"]), -1)
X_test  = test["embeddings"].reshape(len(test["embeddings"]), -1)
y_train, y_test, names = train["labels"], test["labels"], test["label_names"]


# no hyperparam tuning for this demo

models = {
    "Logistic Regression": OneVsRestClassifier(LogisticRegression(max_iter=1000)),
    "SVM": OneVsRestClassifier(SVC(probability=True)),
    "KNN": OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5))
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)
    results[name] = roc_auc_score(y_test, y_score, average=None)

df = pd.DataFrame(results, index=names)
print(df)
df.to_csv("model_results.csv")