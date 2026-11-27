import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

wine = load_wine()
X, y = wine.data, wine.target

print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(wine.target_names))
print("Feature names:", wine.feature_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

print()
print(f"{'Model':<15}{'Accuracy':>10}")
print("-" * 25)
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:<15}{model.score(X_test, y_test):>10.4f}")

ks = list(range(1, 21))
accs = []
for k in ks:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    accs.append(knn.score(X_test, y_test))

best_k = ks[accs.index(max(accs))]
print()
print("Best k:", best_k, "with accuracy", round(max(accs), 4))

plt.plot(ks, accs, marker="o")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs k")
plt.xticks(ks)
plt.grid(True)
plt.show()
