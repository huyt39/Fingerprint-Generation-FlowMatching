import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.backends.cudnn as cudnn
from pathlib import Path
import logging
import time
from tqdm import tqdm

# Import your model and dataset classes
from flow_matching_model import FlowMatchingModel
from data_preparation import create_dataset_info

def setup_logging(log_path):
    """Setup logging configuration"""
    log_path = Path(log_path)
    log_path.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path / 'training.log'),
            logging.StreamHandler()
        ]
    )

def setup_gpu_optimization():
    """Setup GPU optimization settings"""
    # Enable cuDNN benchmark for optimal performance
    cudnn.benchmark = True
    
    # Set deterministic to False for better performance
    torch.backends.cudnn.deterministic = False
    
    # Enable cuDNN auto-tuner
    torch.backends.cudnn.enabled = True
    
    # Memory optimization
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.3)  # Use only 30% of GPU memory
    
    print(f"GPU Optimization Settings:")
    print(f"  cuDNN Benchmark: {cudnn.benchmark}")
    print(f"  cuDNN Deterministic: {torch.backends.cudnn.deterministic}")
    print(f"  cuDNN Enabled: {torch.backends.cudnn.enabled}")
    print(f"  Memory Fraction: 30%")

def create_data_loaders(config):
    """Create optimized data loaders"""
    from torchvision import datasets, transforms
    
    # Data augmentation and preprocessing
    transform = transforms.Compose([
        transforms.Resize((config['data']['image_size'], config['data']['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Load dataset
    data_root = Path(config['data']['processed_data_root'])
    train_dataset = datasets.ImageFolder(
        root=str(data_root / "train"),
        transform=transform
    )
    
    # Create data loader with optimized settings
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory'],
        persistent_workers=config['data']['persistent_workers'],
        drop_last=True
    )
    
    print(f"Data Loader Configuration:")
    print(f"  Batch Size: {config['data']['batch_size']}")
    print(f"  Num Workers: {config['data']['num_workers']}")
    print(f"  Pin Memory: {config['data']['pin_memory']}")
    print(f"  Persistent Workers: {config['data']['persistent_workers']}")
    print(f"  Dataset Size: {len(train_dataset)}")
    
    return train_loader

def train_epoch(model, train_loader, config):
    """Train for one epoch using FlowMatchingModel's train_step"""
    total_loss = 0
    num_batches = len(train_loader)
    
    progress_bar = tqdm(train_loader, desc="Training")
    
    for batch_idx, batch in enumerate(progress_bar):
        # Use model's built-in train_step
        loss = model.train_step(batch)
        
        total_loss += loss
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{loss:.4f}',
            'Avg Loss': f'{total_loss/(batch_idx+1):.4f}'
        })
        
        # Log at specified intervals
        if batch_idx % config['training']['log_interval'] == 0:
            logging.info(f'Batch {batch_idx}/{num_batches}, Loss: {loss:.4f}')
    
    return total_loss / num_batches

def main():
    parser = argparse.ArgumentParser(description='Train Flow Matching Model')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logging
    setup_logging(config['paths']['log_path'])
    logging.info("Starting training with optimized GPU settings")
    
    # Setup GPU optimization
    setup_gpu_optimization()
    
    # Device setup
    device = torch.device(config['hardware']['device'])
    logging.info(f"Using device: {device}")
    
    # Create data loaders
    train_loader = create_data_loaders(config)
    
    # Initialize model
    model = FlowMatchingModel(
        image_size=config['data']['image_size'],
        device=device
    )
    
    # Print model summary
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    logging.info(f"Total parameters: {total_params:,}")
    logging.info(f"Trainable parameters: {trainable_params:,}")
    
    # Model already has optimizer built-in
    # We'll use the model's internal optimizer
    
    # Create output directories
    model_save_path = Path(config['paths']['model_save_path'])
    model_save_path.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    best_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(config['training']['num_epochs']):
        epoch_start_time = time.time()
        
        # Train one epoch
        train_loss = train_epoch(model, train_loader, config)
        
        epoch_time = time.time() - epoch_start_time
        
        logging.info(f'Epoch {epoch+1}/{config["training"]["num_epochs"]}:')
        logging.info(f'  Train Loss: {train_loss:.4f}')
        logging.info(f'  Epoch Time: {epoch_time:.2f}s')
        
        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            model.save_model(str(model_save_path / 'best_model.pth'))
            logging.info(f'  New best model saved! Loss: {train_loss:.4f}')
        
        # Save checkpoint at intervals
        if (epoch + 1) % config['training']['save_interval'] == 0:
            model.save_model(str(model_save_path / f'checkpoint_epoch_{epoch+1}.pth'))
    
    total_time = time.time() - start_time
    logging.info(f"Training completed in {total_time/3600:.2f} hours")
    logging.info(f"Best loss: {best_loss:.4f}")

if __name__ == "__main__":
    main()