#!/bin/bash
echo "Starting training"

cd /huy_workspace/fingerprint_generation

if [ ! -d "processed_data/train" ]; then
    echo "Preparing data first..."
    python scripts/data_preparation.py
fi

echo "Submitting SLURM job..."
sbatch train_job.sh

echo "Job submitted! Check logs/ directory for output and error files."
echo "To monitor job status, use: squeue -u $USER" 