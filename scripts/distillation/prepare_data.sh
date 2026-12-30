#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [ ! -f data/train/afdbreps_l-512_plddt-70/info.csv ] ||
   [ ! -f data/train/pinder/2024-02/info.csv ]; then
    bash scripts/setup/download.sh --data
fi

archive=UP000000805_243232_METJA_v4.tar
archive_path="data/train/source_archives/$archive"
mkdir -p "$(dirname "$archive_path")"
if [ ! -s "$archive_path" ]; then
    curl -4 -fL -C - --retry 10 --retry-all-errors --retry-delay 2 \
        -o "$archive_path.part" \
        "https://ftp.ebi.ac.uk/pub/databases/alphafold/v4/$archive"
    tar -tf "$archive_path.part" >/dev/null
    mv "$archive_path.part" "$archive_path"
fi

python scripts/setup/prepare_distillation_data.py \
    --afdb-archive "$archive_path" --max-steps "${PDD_MAX_STEPS:-1000}"
echo "Training data ready: data/train/pdd_prepared/distillation.yaml"
