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
    downloaded=false
    for attempt in $(seq 1 30); do
        echo "AFDB download attempt $attempt (saved: $(stat -c %s "$archive_path.part" 2>/dev/null || echo 0) bytes)"
        if curl -4 -fLsS -C - --connect-timeout 15 --max-time 180 \
            --speed-limit 10240 --speed-time 30 -o "$archive_path.part" \
            "https://ftp.ebi.ac.uk/pub/databases/alphafold/v4/$archive"; then
            downloaded=true
            break
        fi
        sleep 3
    done
    if [ "$downloaded" != true ]; then
        echo "AFDB download failed after 30 attempts; partial archive kept at $archive_path.part" >&2
        exit 1
    fi
    tar -tf "$archive_path.part" >/dev/null
    mv "$archive_path.part" "$archive_path"
fi

python scripts/setup/prepare_distillation_data.py \
    --afdb-archive "$archive_path" --max-steps "${PDD_MAX_STEPS:-20000}"
echo "Training data ready: data/train/pdd_prepared/distillation.yaml"
