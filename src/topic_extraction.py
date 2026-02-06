import os
import json
import dashscope
import pandas as pd
import numpy as np
from http import HTTPStatus
from tqdm import tqdm
from sklearn.metrics.pairwise import euclidean_distances
from . import config

def get_prompt_template():
    """Loads the prompt template from the configured resource file."""
    if not config.PROMPT_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Prompt resource not found at: {config.PROMPT_TEMPLATE_PATH}")
    
    with open(config.PROMPT_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return f.read()

def select_representative_papers(df, embeddings, cluster_id, n_papers=5):
    """
    Selects representative papers for a cluster.
    Strategy: Find papers closest to the centroid of the cluster.
    """
    cluster_indices = df[df['cluster'] == cluster_id].index
    if len(cluster_indices) == 0:
        return []
    
    cluster_embeddings = embeddings[cluster_indices]
    centroid = np.mean(cluster_embeddings, axis=0).reshape(1, -1)
    
    # Calculate distances to centroid
    dists = euclidean_distances(cluster_embeddings, centroid).flatten()
    
    # Get indices of closest papers
    closest_indices_local = np.argsort(dists)[:n_papers]
    closest_indices_global = cluster_indices[closest_indices_local]
    
    return df.loc[closest_indices_global]

def format_papers_for_prompt(papers):
    """
    Formats selected papers into the string format expected by the prompt.
    """
    input_text = ""
    for _, row in papers.iterrows():
        title = row.get('title', 'No Title')
        abstract = row.get('abstract', 'No Abstract')
        input_text += f"Title: {title}\nAbstract: {abstract}\n\n"
    return input_text

def extract_topic_for_cluster(cluster_id, papers_text):
    """
    Calls the LLM to extract the topic.
    """
    try:
        prompt_content = get_prompt_template()
    except Exception as e:
        print(f"Error loading prompt: {e}")
        return None

    messages = [
        {
            "role": "system",
            "content": prompt_content
        },
        {
            "role": "user",
            "content": papers_text
        },
    ]
    
    try:
        response = dashscope.Generation.call(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            model="qwen-plus-2025-12-01",
            messages=messages,
            result_format="message",
            enable_thinking=True, # Enable deep thinking as requested in demo
        )
        
        if response.status_code == HTTPStatus.OK:
            content = response.output.choices[0].message.content
            # Cleanup markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                 content = content.split("```")[0].strip()
            
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"Failed to parse JSON for cluster {cluster_id}. Raw content: {content}")
                return {
                    "theme name": f"Cluster {cluster_id}",
                    "theme description": "Failed to parse LLM output."
                }
        else:
            print(f"Error calling LLM for cluster {cluster_id}: {response.message}")
            return None
            
    except Exception as e:
        print(f"Exception for cluster {cluster_id}: {e}")
        return None



def update_topics_with_centroids(df, embeddings, topics):
    """
    Calculates the index of the representative (centroid) paper for each cluster
    and updates the topics dictionary.
    """
    print("Updating topics with centroid paper indices...")
    updated = False
    
    for cluster_id in df['cluster'].unique():
        cluster_key = str(cluster_id)
        if cluster_key not in topics:
            continue
            
        # If already calculated, skip
        if 'centroid_paper_index' in topics[cluster_key]:
            continue

        # Find closest paper to centroid
        cluster_indices = df[df['cluster'] == cluster_id].index
        if len(cluster_indices) == 0:
            continue
            
        cluster_embeddings = embeddings[cluster_indices]
        centroid = np.mean(cluster_embeddings, axis=0).reshape(1, -1)
        dists = euclidean_distances(cluster_embeddings, centroid).flatten()
        
        # Get local index of min dist
        closest_idx_local = np.argmin(dists)
        # Convert to global dataframe index
        closest_idx_global = cluster_indices[closest_idx_local]
        
        topics[cluster_key]['centroid_paper_index'] = int(closest_idx_global)
        updated = True

    if updated:
        print(f"Saving updated topics with centroids to {config.TOPICS_PATH}...")
        with open(config.TOPICS_PATH, 'w') as f:
            json.dump(topics, f, indent=2, ensure_ascii=False)
    else:
        print("Topics already contain centroid indices.")

def run_topic_extraction_pipeline():
    """
    Main function to run topic extraction for all clusters.
    """
    print("Starting topic extraction...")
    
    if not config.CLUSTERED_DATA_PATH.exists():
        print("Clustered data not found. Run processing pipeline first.")
        return

    # Load data
    df = pd.read_pickle(config.CLUSTERED_DATA_PATH)
    
    if config.EMBEDDINGS_PATH.exists():
        with open(config.EMBEDDINGS_PATH, 'rb') as f:
            embeddings = pickle.load(f)
    else:
        print("Embeddings file not found. Run processing pipeline first.")
        return

    # Check alignment
    if len(df) != len(embeddings):
        print("Dataframe and embeddings length mismatch!")
        return

    # Load existing topics if available to resume
    topics = {}
    if config.TOPICS_PATH.exists():
        try:
            with open(config.TOPICS_PATH, 'r') as f:
                topics = json.load(f)
            print(f"Loaded {len(topics)} existing topics.")
        except:
            print("Could not load existing topics, starting fresh.")

    unique_clusters = sorted(df['cluster'].unique())
    
    # 1. LLM Extraction Loop
    for cluster_id in tqdm(unique_clusters, desc="Extracting Topics"):
        cluster_key = str(cluster_id)
        if cluster_key in topics:
             continue

        # Select papers
        selected_papers = select_representative_papers(df, embeddings, cluster_id)
        
        if selected_papers.empty:
            continue
            
        # Format input
        input_text = format_papers_for_prompt(selected_papers)
        
        # Call LLM
        topic_info = extract_topic_for_cluster(cluster_id, input_text)
        
        if topic_info:
            topics[cluster_key] = topic_info
        else:
            topics[cluster_key] = {
                "theme name": f"Cluster {cluster_id}",
                "theme description": "Topic extraction failed."
            }
        
        # Save incrementally
        with open(config.TOPICS_PATH, 'w') as f:
            json.dump(topics, f, indent=2, ensure_ascii=False)

    # 2. Centroid Calculation (Post-processing)
    update_topics_with_centroids(df, embeddings, topics)

    print("Topic extraction complete.")

if __name__ == "__main__":
    import pickle
    run_topic_extraction_pipeline()
else:
    import pickle
