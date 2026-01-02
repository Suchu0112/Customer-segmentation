import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r'c:\Users\suchi\Desktop\Customer-segmentation\data\Mall_Customers.csv')
print(df.head())
print(df.info())
print(df.describe())

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
for k in range(1, 201):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 201), wcss)
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal K')
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42)
df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='KMeans_Cluster',
    palette='Set2',
    data=df
)
plt.title('Customer Segmentation using K-Means')
plt.show()

fig = px.scatter(
    df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    color='KMeans_Cluster',
    title='Interactive Customer Segmentation (K-Means)'
)
fig.show()

dbscan = DBSCAN(eps=0.5, min_samples=5)
df['DBSCAN_Cluster'] = dbscan.fit_predict(X_scaled)

sns.scatterplot(
    x=X_scaled[:, 0],
    y=X_scaled[:, 1],
    hue=df['DBSCAN_Cluster'],
    palette='tab10'
)
plt.title('Customer Segmentation using DBSCAN')
plt.show()

#comparison K-means elbow method and dbscan
from sklearn.metrics import silhouette_score

kmeans_score = silhouette_score(X_scaled, df['KMeans_Cluster'])
print("K-Means Silhouette Score:", kmeans_score)

dbscan_labels = df['DBSCAN_Cluster']
mask = dbscan_labels != -1

dbscan_score = silhouette_score(X_scaled[mask], dbscan_labels[mask])
print("DBSCAN Silhouette Score:", dbscan_score)