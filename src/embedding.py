import json
import time
import pickle
import dashscope
from tqdm import tqdm
import pandas as pd
import numpy as np
from http import HTTPStatus
from . import config

def load_data(filepath):
    """Loads the raw JSON data."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def generate_embeddings(texts):
    """
    Generates embeddings for a list of texts using Ali dashscope.
    Handles batching.
    """
    embeddings = []
    
    # Process in batches
    for i in tqdm(range(0, len(texts), config.BATCH_SIZE), desc="Generating Embeddings"):
        batch_texts = texts[i : i + config.BATCH_SIZE]
        
        try:
            resp = dashscope.TextEmbedding.call(
                model=config.EMBEDDING_MODEL,
                input=batch_texts
            )
            
            if resp.status_code == HTTPStatus.OK:
                # The API returns a list of results, we need to extract 'embedding' from each
                # Ensure the order matches
                batch_embeddings = [item['embedding'] for item in resp.output['embeddings']]
                embeddings.extend(batch_embeddings)
            else:
                print(f"Error in batch {i}: {resp}")
                # Append None or zeros? Better to raise or handle gracefully.
                # For prototype, we might skip or fill with zeros, but let's try to be robust.
                # If one fails, maybe just fail the whole thing for now or retry.
                # Let's simple retry once then fail.
                print("Retrying batch...")
                time.sleep(1)
                resp = dashscope.TextEmbedding.call(
                    model=config.EMBEDDING_MODEL,
                    input=batch_texts
                )
                if resp.status_code == HTTPStatus.OK:
                     batch_embeddings = [item['embedding'] for item in resp.output['embeddings']]
                     embeddings.extend(batch_embeddings)
                else:
                    raise Exception(f"Failed to fetch embeddings: {resp}")

        except Exception as e:
            print(f"Exception processing batch {i}: {e}")
            raise e
            
        # Rate limit prevention (simple sleep)
        time.sleep(0.1)

    return np.array(embeddings)

def get_embeddings_pipeline():
    """
    Orchestrates loading data, checking cache, and generating embeddings.
    Returns:
        pd.DataFrame: DataFrame with original data and 'embedding' column (or just aligned)
        np.ndarray: Embedding matrix
    """
    # Ensure processed directory exists
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data(config.RAW_DATA_PATH)
    df = pd.DataFrame(data)
    
    # We use 'abstract' for embedding. Fill NA if any.
    texts = df['abstract'].fillna("").tolist()
    
    # Check cache
    if config.EMBEDDINGS_PATH.exists():
        print(f"Loading cached embeddings from {config.EMBEDDINGS_PATH}...")
        with open(config.EMBEDDINGS_PATH, 'rb') as f:
            embeddings = pickle.load(f)
            
        if len(embeddings) != len(texts):
            print("Cached embeddings count mismatch. Regenerating...")
            embeddings = generate_embeddings(texts)
            with open(config.EMBEDDINGS_PATH, 'wb') as f:
                pickle.dump(embeddings, f)
    else:
        print("Generating new embeddings...")
        embeddings = generate_embeddings(texts)
        with open(config.EMBEDDINGS_PATH, 'wb') as f:
            pickle.dump(embeddings, f)
            
    return df, embeddings
