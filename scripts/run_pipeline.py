import sys
from pathlib import Path

# Add the project root to sys.path so we can import src modules
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src import processing
from src import topic_extraction

if __name__ == "__main__":
    processing.run_processing_pipeline()
    topic_extraction.run_topic_extraction_pipeline()
