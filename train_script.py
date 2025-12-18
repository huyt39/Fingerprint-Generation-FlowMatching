#!/usr/bin/env python3
# train_script.py

import sys
import os
from pathlib import Path

# Add scripts to path
sys.path.append('scripts')

from flow_matching_model import FlowMatchingModel, FingerprintDataset, train_model
from torch.utils.data import DataLoader

def main():
    print("=== Enhanced Training Script ===")
    
    # Configuration
    batch_size = 8  
    num_epochs = 50
    image_size = 1024
    
    print(f"Configuration:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Epochs: {num_epochs}")
    print(f"  - Image size: {image_size}x{image_size}")
    
    # Create dataset and dataloader
    print("Loading dataset...")
    dataset = FingerprintDataset("processed_data", image_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Dataloader batches: {len(dataloader)}")
    
    # Initialize model
    print("Initializing model...")
    model = FlowMatchingModel(image_size)
    
    # Train model
    print("Starting training...")
    train_model(model, dataloader, num_epochs, "models")
    
    print("Training completed!")

if __name__ == "__main__":
    main()