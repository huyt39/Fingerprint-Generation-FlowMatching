import sys
import os
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add scripts to path
sys.path.append('scripts')

from flow_matching_model import FlowMatchingModel

def main():
    print("=== Generation Script ===")
    
    # Configuration
    image_size = 1024
    model_path = "models/flow_matching_final.pth"
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"Model not found at {model_path}")
        return
    
    # Initialize model
    print("Loading model...")
    model = FlowMatchingModel(image_size)
    model.load_model(model_path)
    
    # Generate samples
    print("Generating samples...")
    samples = model.generate(num_samples=8, num_steps=200)
    
    # Save samples
    print("Saving samples...")
    for i, sample in enumerate(samples):
        sample_img = sample.permute(1, 2, 0).cpu().numpy()
        sample_img = np.clip(sample_img, 0, 1)
        
        # Save as numpy array
        np.save(f"generated_samples/sample_{i+1}.npy", sample_img)
        
        # Save as image
        plt.imsave(f"generated_samples/sample_{i+1}.png", sample_img, cmap='gray')
    
    print("Generation completed!")

if __name__ == "__main__":
    main()