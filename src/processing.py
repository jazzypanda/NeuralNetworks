import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import umap
import pickle
from . import config
from . import embedding

def perform_clustering(embeddings, n_clusters=8):
    """
    Clusters the embeddings using KMeans.
    """
    print(f"Clustering with KMeans (k={n_clusters})...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    return labels

def perform_reduction(embeddings, n_components=2, n_neighbors=15, min_dist=0.1):
    """
    Reduces dimensionality using UMAP.
    """
    print("Reducing dimensionality with UMAP...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
        metric='cosine' # Cosine is usually better for text embeddings
    )
    reduced_data = reducer.fit_transform(embeddings)
    return reduced_data

def run_processing_pipeline():
    """
    Full pipeline: Embed -> Cluster -> Reduce (2D & 3D) -> Save.
    Preserves existing clusters/2D projection if they exist.
    """
    # 1. Get Embeddings
    df, embeddings = embedding.get_embeddings_pipeline()
    
    # Check if we already have processed data to preserve clusters
    if config.CLUSTERED_DATA_PATH.exists():
        print(f"Loading existing processed data from {config.CLUSTERED_DATA_PATH}...")
        existing_df = pd.read_pickle(config.CLUSTERED_DATA_PATH)
        # Merge existing useful columns (cluster, x, y) into the fresh df (which matches embeddings order)
        # We assume the order hasn't changed since we load from the same source.
        if len(existing_df) == len(df):
            if 'cluster' in existing_df.columns:
                df['cluster'] = existing_df['cluster']
                print("Preserved existing clusters.")
            if 'x' in existing_df.columns and 'y' in existing_df.columns:
                df['x'] = existing_df['x']
                df['y'] = existing_df['y']
                print("Preserved existing 2D coordinates.")
            if 'x_3d' in existing_df.columns:
                 df['x_3d'] = existing_df['x_3d']
                 df['y_3d'] = existing_df['y_3d']
                 df['z_3d'] = existing_df['z_3d']
                 print("Preserved existing 3D coordinates.")

    # 2. Cluster (if needed)
    if 'cluster' not in df.columns:
        # You might want to let the user choose K, but for static processing we pick a reasonable default
        labels = perform_clustering(embeddings, n_clusters=15)
        df['cluster'] = labels
    
    # 3. Reduce 2D (if needed)
    if 'x' not in df.columns or 'y' not in df.columns:
        reduced = perform_reduction(embeddings, n_components=2)
        df['x'] = reduced[:, 0]
        df['y'] = reduced[:, 1]
        
    # 4. Reduce 3D (if needed)
    if 'x_3d' not in df.columns:
        print("Reducing dimensionality with UMAP (3D)...")
        reduced_3d = perform_reduction(embeddings, n_components=3)
        df['x_3d'] = reduced_3d[:, 0]
        df['y_3d'] = reduced_3d[:, 1]
        df['z_3d'] = reduced_3d[:, 2]
    
    # 5. Save
    print(f"Saving processed data to {config.CLUSTERED_DATA_PATH}...")
    df.to_pickle(config.CLUSTERED_DATA_PATH)
    print("Done!")

if __name__ == "__main__":
    run_processing_pipeline()
