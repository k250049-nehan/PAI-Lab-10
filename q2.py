from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

def confusion(y_true, y_pred):
    TP = TN = FP = FN = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            TP += 1
        elif t == 0 and p == 0:
            TN += 1
        elif t == 0 and p == 1:
            FP += 1
        else:
            FN += 1
    return TP, TN, FP, FN

def precision(y_true, y_pred):
    TP, TN, FP, FN = confusion(y_true, y_pred)
    return TP / (TP + FP)

def recall(y_true, y_pred):
    TP, TN, FP, FN = confusion(y_true, y_pred)
    return TP / (TP + FN)

def f1(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r)

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42, stratify=data.target)

tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)

TP, TN, FP, FN = confusion(y_test, y_pred)
print("TP =", TP, "TN =", TN, "FP =", FP, "FN =", FN)
print("Accuracy :", round((TP + TN) / (TP + TN + FP + FN), 4))
print("Precision:", round(precision(y_test, y_pred), 4))
print("Recall   :", round(recall(y_test, y_pred), 4))
print("F1-score :", round(f1(y_test, y_pred), 4))

print()
print("Confusion matrix (sklearn):")
print(confusion_matrix(y_test, y_pred))
print()
print(classification_report(y_test, y_pred, target_names=data.target_names))

print("Note: in this dataset label 1 = benign and label 0 = malignant.")
print()
print("Explanation:")
print("Recall is the most important metric for cancer detection.")
print("A false negative means a sick patient is told they are healthy and gets no treatment.")
print("A false positive only leads to extra tests, which is far less harmful.")
print("So we want to find as many real cancer cases as possible, i.e. a high recall.")
