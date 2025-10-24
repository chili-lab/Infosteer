import os
import torch
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

def load_weights(weights_path):
    """
    Load down projection weights from saved file.
    
    Args:
        weights_path: Path to the saved weights file
    
    Returns:
        Dictionary of down projection weights
    """
    print(f"Loading weights from: {weights_path}")
    weights = torch.load(weights_path)
    return weights

def cluster_weights(weights_dict, n_clusters=8, output_dir="clustering_results"):
    """
    Perform k-means clustering on down projection weights for each layer.
    
    Args:
        weights_dict: Dictionary of down projection weights
        n_clusters: Number of clusters for k-means
        output_dir: Directory to save clustering results
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Store clustering results
    clustering_results = {}
    
    # Create JSONL file for all results
    jsonl_path = os.path.join(output_dir, "clustering_results.jsonl")
    
    with open(jsonl_path, 'w') as jsonl_file:
        for name, weight in tqdm(weights_dict.items(), desc="Clustering weights"):
            print(f"Processing {name} with shape {weight.shape}")
            
            # Convert to numpy for sklearn
            weight_np = weight.numpy()
            
            # Transpose to get (dm, d) shape where each row is a data point
            # This is because sklearn expects samples as rows
            weight_np = weight_np.T
            
            # Perform k-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(weight_np)
            
            # Store results
            layer_name = name.split('.')[-3]  # Extract layer name
            result = {
                'name': name,
                'layer_name': layer_name,
                'labels': cluster_labels.tolist(),
                'centroids': kmeans.cluster_centers_.tolist(),
                'inertia': float(kmeans.inertia_)
            }
            
            # Write result to JSONL file
            jsonl_file.write(json.dumps(result) + '\n')
            
            # Store in memory for later use
            clustering_results[name] = {
                'labels': cluster_labels,
                'centroids': kmeans.cluster_centers_,
                'inertia': kmeans.inertia_
            }
            
            # Visualize clustering results
            visualize_clusters(weight_np, cluster_labels, name, output_dir)
            
            # Save cluster labels as JSONL
            labels_path = os.path.join(output_dir, f"{layer_name}_cluster_labels.jsonl")
            with open(labels_path, 'w') as f:
                json.dump({'name': name, 'layer_name': layer_name, 'labels': cluster_labels.tolist()}, f)
            
            print(f"Saved cluster labels to {labels_path}")
    
    print(f"Saved all clustering results to {jsonl_path}")
    
    return clustering_results

def visualize_clusters(data, labels, name, output_dir):
    """
    Visualize clustering results using PCA for dimensionality reduction.
    
    Args:
        data: Weight matrix in shape (dm, d)
        labels: Cluster labels
        name: Name of the layer
        output_dir: Directory to save visualizations
    """
    # Use PCA to reduce to 2 dimensions for visualization
    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data)
    
    # Create scatter plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(data_2d[:, 0], data_2d[:, 1], c=labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter, label='Cluster')
    
    # Clean up name for title
    layer_name = name.split('.')[-3]
    plt.title(f'K-means Clustering of {layer_name} Down Projection Weights')
    plt.xlabel(f'PCA Component 1 (Explained Variance: {pca.explained_variance_ratio_[0]:.2f})')
    plt.ylabel(f'PCA Component 2 (Explained Variance: {pca.explained_variance_ratio_[1]:.2f})')
    
    # Save figure
    fig_path = os.path.join(output_dir, f"{layer_name}_clusters.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {fig_path}")

def main():
    # Define paths
    weights_path = "/home/cd110/chili-theory/if-tuning/weight_projection/saved_weights/Qwen_Qwen2.5-0.5B-Instruct_down_proj.pt"
    output_dir = "clustering_results"
    
    # Number of clusters
    n_clusters = 8
    
    # Load weights
    weights_dict = load_weights(weights_path)
    
    # Perform clustering
    clustering_results = cluster_weights(weights_dict, n_clusters, output_dir)
    
    print("Clustering and visualization completed successfully!")

if __name__ == "__main__":
    main()
