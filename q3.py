import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(n_samples=200, centers=[[25, 20], [25, 80], [55, 50], [85, 20], [85, 80]],
                  cluster_std=6, random_state=3)

inertias = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    inertias.append(km.inertia_)

plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

best_k = 5
print("Best k (elbow):", best_k)

kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
labels = kmeans.fit_predict(X)
centers = kmeans.cluster_centers_

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=20)
plt.scatter(centers[:, 0], centers[:, 1], c="red", marker="X", s=200)
plt.xlabel("Annual Income (k)")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()

def name_cluster(income, spending):
    if income < 40:
        inc = "Low income"
    elif income < 70:
        inc = "Medium income"
    else:
        inc = "High income"
    if spending < 40:
        sp = "low spending"
    elif spending < 65:
        sp = "medium spending"
    else:
        sp = "high spending"
    return inc + ", " + sp

print()
for i in range(best_k):
    count = list(labels).count(i)
    income, spending = centers[i]
    print("Cluster", i)
    print("  Customers:", count)
    print("  Centroid : income =", round(income, 2), ", spending =", round(spending, 2))
    print("  Name     :", name_cluster(income, spending))
