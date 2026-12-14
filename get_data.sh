#!/usr/bin/env bash
# Download the MoleculeNet BBBP dataset into data/BBBP.csv
set -euo pipefail
mkdir -p data
URL=https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/BBBP.csv
curl -sSL --retry 3 -o data/BBBP.csv "$URL"
echo "Saved data/BBBP.csv ($(wc -l < data/BBBP.csv) lines)"
