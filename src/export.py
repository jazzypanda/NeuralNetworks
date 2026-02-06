import pandas as pd
import json
from pathlib import Path
from . import config

def export_cluster(cluster_id, output_path):
    """
    Exports papers from a specific cluster to a JSON file,
    matching the original data schema.
    
    Args:
        cluster_id (int): The ID of the cluster to export.
        output_path (str): The path to the output JSON file.
    """
    output_path = Path(output_path)
    
    # 1. Load clustered data
    if not config.CLUSTERED_DATA_PATH.exists():
        print(f"Error: Clustered data not found at {config.CLUSTERED_DATA_PATH}. Please run the pipeline first.")
        return
    
    df = pd.read_pickle(config.CLUSTERED_DATA_PATH)
    
    # 2. Filter by cluster
    # Ensure cluster_id is int as KMeans labels are ints
    try:
        cluster_id = int(cluster_id)
    except ValueError:
        print(f"Error: Cluster ID must be an integer.")
        return
        
    if 'cluster' not in df.columns:
        print("Error: 'cluster' column not found in data. Has clustering been performed?")
        return

    filtered_df = df[df['cluster'] == cluster_id]
    
    if filtered_df.empty:
        print(f"Warning: No papers found for cluster {cluster_id}")
        # We still might want to create an empty file or just return?
        # Usually better to inform user.
        return

    # 3. Determine original columns
    # We load the original JSON to get the schema keys.
    if not config.RAW_DATA_PATH.exists():
         print(f"Error: Raw data not found at {config.RAW_DATA_PATH}")
         return

    try:
        with open(config.RAW_DATA_PATH, 'r', encoding='utf-8') as f:
            # We assume the first record is representative of the schema
            # We read a chunk to avoid loading massive files if possible, 
            # but standard json.load loads all. Given the context (40k records), it's fine (~50MB?).
            original_data = json.load(f)
            if original_data and isinstance(original_data, list):
                original_keys = list(original_data[0].keys())
            else:
                print("Error: Original data is empty or not a list of objects.")
                return
    except Exception as e:
        print(f"Error reading raw data: {e}")
        return

    # 4. Select columns
    # Check if all original keys are in df columns
    valid_keys = [k for k in original_keys if k in df.columns]
    
    export_df = filtered_df[valid_keys]
    
    # 5. Export
    # Convert to list of dicts
    export_data = export_df.to_dict(orient='records')
    
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=4, ensure_ascii=False)
        print(f"Successfully exported {len(export_data)} papers from cluster {cluster_id} to {output_path}")
    except Exception as e:
        print(f"Error writing output file: {e}")
