
import torch
import numpy as np
from pathlib import Path
import argparse
import yaml
import matplotlib.pyplot as plt
from tqdm import tqdm

from flow_matching_model import FlowMatchingModel

def load_config(config_path):
    """Load configuration"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def generate_samples(model, config, num_samples=None, num_steps=None):
    """Generate fingerprint samples"""
    if num_samples is None:
        num_samples = config['generation']['num_samples']
    if num_steps is None:
        num_steps = config['generation']['num_steps']
    
    print(f" Generating {num_samples} samples with {num_steps} steps...")
    
    samples = model.generate(num_samples=num_samples, num_steps=num_steps)
    return samples

def save_samples(samples, output_path, prefix="generated"):
    """Save generated samples"""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f" Saving samples to {output_path}...")
    
    # Save individual samples
    for i, sample in enumerate(tqdm(samples, desc="Saving samples")):
        # Convert to image format
        sample_img = sample.permute(1, 2, 0).cpu().numpy()
        sample_img = np.clip(sample_img, 0, 1)
        
        # Save as PNG
        output_file = output_path / f"{prefix}_fingerprint_{i:03d}.png"
        plt.imsave(output_file, sample_img)
    
    # Create grid visualization
    n_samples = len(samples)
    grid_size = int(np.ceil(np.sqrt(n_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(16, 16))
    if grid_size == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, sample in enumerate(samples):
        sample_img = sample.permute(1, 2, 0).cpu().numpy()
        sample_img = np.clip(sample_img, 0, 1)
        
        axes[i].imshow(sample_img)
        axes[i].set_title(f"Sample {i+1}")
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(n_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    grid_file = output_path / f"{prefix}_samples_grid.png"
    plt.savefig(grid_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f" Saved {n_samples} individual samples and grid visualization")
    return output_path

def main():
    """Main generation function"""
    parser = argparse.ArgumentParser(description="Generate fingerprint samples")
    parser.add_argument("--config", type=str, default="configs/training_config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--num-samples", type=int, default=None,
                       help="Number of samples to generate")
    parser.add_argument("--num-steps", type=int, default=None,
                       help="Number of generation steps")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory")
    parser.add_argument("--prefix", type=str, default="generated",
                       help="Prefix for output files")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.output:
        config['paths']['output_path'] = args.output
    
    print("Flow Matching Fingerprint Generation")
    print("="*50)
    print(f"Config: {args.config}")
    print(f"Model: {args.model}")
    print(f"Output: {config['paths']['output_path']}")
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"Model not found: {args.model}")
        return
    
    # Initialize model
    print(" Loading model...")
    model = FlowMatchingModel(config['data']['image_size'])
    model.load_model(args.model)
    
    # Generate samples
    samples = generate_samples(model, config, args.num_samples, args.num_steps)
    
    # Save samples
    output_path = save_samples(samples, config['paths']['output_path'], args.prefix)
    
    print(f"\nGeneration completed!")
    print(f"Samples saved to: {output_path}")
    print(f"Generated {len(samples)} samples")

if __name__ == "__main__":
    main()