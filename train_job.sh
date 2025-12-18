#!/bin/bash -l

#SBATCH --job-name=fingerprint_training    # Name for your job
#SBATCH --comment="Flow Matching Fingerprint"  # Comment for your job

#SBATCH --partition=defq                # Partition to run your job on

#SBATCH --output=logs/%x_%j.out          # Output file
#SBATCH --error=logs/%x_%j.err           # Error file

#SBATCH --nodelist=dgx02,dgx01        # Choose node list
#SBATCH --time=14-00:00:00                  # Time limit
#SBATCH --nodes=1                           # How many nodes to run on
#SBATCH --gres=gpu:a100:1      # gpu requirements
#SBATCH --ntasks=1                          # How many tasks per node
#SBATCH --cpus-per-task=32            # Number of CPUs per task
#SBATCH --mem-per-cpu=10g               # Memory per CPU

# Load necessary modules (adjust based on your cluster)
module load cuda/11.8
module load python/3.9

# Activate virtual environment if needed
# source /path/to/your/venv/bin/activate

# Check GPU status
nvidia-smi

# Set environment variables for better performance
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32

# Navigate to project directory
cd /huy_workspace/fingerprint_generation

# Create logs directory if it doesn't exist
mkdir -p logs

# Run the training script
python scripts/train.py --config configs/training_config.yaml

echo "Training job completed!"