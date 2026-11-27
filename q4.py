import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

digits = load_digits()
X, y = digits.data, digits.target

X_scaled = StandardScaler().fit_transform(X)

pca2 = PCA(n_components=2)
X_2d = pca2.fit_transform(X_scaled)

plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap="tab10", s=10)
plt.colorbar(label="Digit")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Digits - PCA (2 components)")
plt.show()

pca_full = PCA().fit(X_scaled)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)
n_components = int(np.argmax(cumulative >= 0.95)) + 1
print("Components needed for 95% variance:", n_components)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

start = time.time()
knn_full = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
train_full = time.time() - start
start = time.time()
acc_full = knn_full.score(X_test, y_test)
pred_full = time.time() - start

pca = PCA(n_components=n_components)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

start = time.time()
knn_pca = KNeighborsClassifier(n_neighbors=5).fit(X_train_pca, y_train)
train_pca = time.time() - start
start = time.time()
acc_pca = knn_pca.score(X_test_pca, y_test)
pred_pca = time.time() - start

print()
print(f"{'Model':<22}{'Features':>10}{'Accuracy':>10}{'Train (s)':>12}{'Predict (s)':>13}")
print(f"{'KNN original':<22}{X_train.shape[1]:>10}{acc_full:>10.4f}{train_full:>12.5f}{pred_full:>13.5f}")
print(f"{'KNN PCA (95%)':<22}{X_train_pca.shape[1]:>10}{acc_pca:>10.4f}{train_pca:>12.5f}{pred_pca:>13.5f}")

print()
print("Observation:")
print("PCA reduced the features from 64 to", X_train_pca.shape[1], "while keeping 95% of the variance.")
print("The accuracy stays almost the same (", round(acc_full, 4), "vs", round(acc_pca, 4), ").")
print("With fewer features the distance calculations are cheaper, so prediction is usually faster.")
print("So PCA gives a smaller and faster model without losing much accuracy.")
