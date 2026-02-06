import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "neural_networks_2024_2025.json"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_PATH = PROCESSED_DATA_DIR / "embeddings.pkl"
CLUSTERED_DATA_PATH = PROCESSED_DATA_DIR / "clustered_data.pkl"
TOPICS_PATH = PROCESSED_DATA_DIR / "topics.json"
PROMPT_TEMPLATE_PATH = BASE_DIR / "resources" / "prompts" / "topic_extraction.txt"

# Model Config
EMBEDDING_MODEL = "text-embedding-v4"
BATCH_SIZE = 10 # Conservative batch size
