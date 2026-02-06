import argparse
import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src import export

def main():
    parser = argparse.ArgumentParser(description="Export papers from a specific cluster to JSON.")
    parser.add_argument("cluster_id", type=int, help="The ID of the cluster to export.")
    parser.add_argument("output_file", type=str, help="Path to the output JSON file.")
    
    args = parser.parse_args()
    
    export.export_cluster(args.cluster_id, args.output_file)

if __name__ == "__main__":
    main()
