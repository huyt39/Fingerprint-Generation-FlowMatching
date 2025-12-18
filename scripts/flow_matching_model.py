
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Optional, Tuple

class FingerprintDataset(Dataset):
    """Dataset for fingerprint images"""
    
    def __init__(self, data_root: str, image_size: int = 128, transform=None):
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.transform = transform
        
        # Load image paths
        self.real_images = list((self.data_root / "train" / "real").rglob("*.png"))
        self.fake_images = list((self.data_root / "train" / "fake").rglob("*.png"))
        
        # Combine all images
        self.images = self.real_images + self.fake_images
        self.labels = [1] * len(self.real_images) + [0] * len(self.fake_images)  # 1=real, 0=fake
        
        print(f"Loaded {len(self.images)} images")
        print(f"Real: {len(self.real_images)}, Fake: {len(self.fake_images)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class UNetBlock(nn.Module):
    """UNet block with residual connections"""
    
    def __init__(self, in_channels: int, out_channels: int, time_dim: int = 128):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        )
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.conv_res = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        
    def forward(self, x, time_emb):
        residual = self.conv_res(x)
        
        time_emb = self.time_mlp(time_emb)
        time_emb = time_emb.unsqueeze(-1).unsqueeze(-1)
        
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h + time_emb)
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h + time_emb)
        
        return h + residual

class UNet(nn.Module):
    """UNet architecture for flow matching"""
    
    def __init__(self, in_channels: int = 3, out_channels: int = 3, time_dim: int = 128):
        super().__init__()
        
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        
        # Initial convolution
        self.init_conv = nn.Conv2d(in_channels, 64, 3, padding=1)
        
        # Downsampling
        self.down1 = UNetBlock(64, 128, time_dim)
        self.down2 = UNetBlock(128, 256, time_dim)
        self.down3 = UNetBlock(256, 512, time_dim)
        
        # Middle
        self.mid = UNetBlock(512, 512, time_dim)
        
        # Upsampling
        self.up3 = UNetBlock(1024, 256, time_dim)  # 512 + 512
        self.up2 = UNetBlock(512, 128, time_dim)   # 256 + 256
        self.up1 = UNetBlock(256, 64, time_dim)    # 128 + 128
        
        # Final convolution
        self.final_conv = nn.Conv2d(64, out_channels, 3, padding=1)
        
    def forward(self, x, t):
        # Time embedding
        t = t.unsqueeze(-1).float()
        t = self.time_mlp(t)
        
        # Initial
        x0 = self.init_conv(x)
        
        # Downsampling
        x1 = self.down1(x0, t)
        x2 = self.down2(F.avg_pool2d(x1, 2), t)
        x3 = self.down3(F.avg_pool2d(x2, 2), t)
        
        # Middle
        mid = self.mid(F.avg_pool2d(x3, 2), t)
        
        # Upsampling
        up3 = self.up3(torch.cat([F.interpolate(mid, scale_factor=2), x3], dim=1), t)
        up2 = self.up2(torch.cat([F.interpolate(up3, scale_factor=2), x2], dim=1), t)
        up1 = self.up1(torch.cat([F.interpolate(up2, scale_factor=2), x1], dim=1), t)
        
        # Final
        out = self.final_conv(up1)
        
        return out

class FlowMatchingModel:
    """Flow Matching for fingerprint generation"""
    
    def __init__(self, image_size: int = 128, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.image_size = image_size
        self.device = device
        
        # Initialize model
        self.model = UNet(in_channels=3, out_channels=3).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=1e-6)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        print(f"Model initialized on {device}")
        print(f"Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def get_flow_trajectory(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get flow trajectory between x0 and x1 at time t"""
        # Ensure all tensors are on the same device
        device = x0.device
        x1 = x1.to(device)
        t = t.to(device)
        
        # Reshape t to match x0 dimensions for broadcasting
        # t has shape [batch_size], need [batch_size, 1, 1, 1] for broadcasting
        t_reshaped = t.view(-1, 1, 1, 1)
        
        # Linear interpolation with proper broadcasting
        xt = (1 - t_reshaped) * x0 + t_reshaped * x1
        
        # Velocity field (constant in this simple case)
        vt = x1 - x0
        
        return xt, vt
    
    def train_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> float:
        """Single training step"""
        self.model.train()
        
        images, labels = batch
        images = images.to(self.device)
        batch_size = images.shape[0]
        
        # Sample random times
        t = torch.rand(batch_size, device=self.device)
        
        # Sample noise
        noise = torch.randn_like(images)
        
        # Get flow trajectory
        xt, vt = self.get_flow_trajectory(noise, images, t)
        
        # Predict velocity field
        predicted_vt = self.model(xt, t)
        
        # Compute loss
        loss = self.criterion(predicted_vt, vt)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def generate(self, num_samples: int = 1, num_steps: int = 50) -> torch.Tensor:
        """Generate fingerprints using flow matching"""
        self.model.eval()
        
        with torch.no_grad():
            # Start from noise
            x = torch.randn(num_samples, 3, self.image_size, self.image_size, device=self.device)
            
            # Euler integration
            dt = 1.0 / num_steps
            
            for i in tqdm(range(num_steps), desc="Generating"):
                t = torch.full((num_samples,), i * dt, device=self.device)
                
                # Predict velocity
                v = self.model(x, t)
                
                # Update x
                x = x + v * dt
            
            return x
    
    def save_model(self, path: str):
        """Save model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")

def train_model(model: FlowMatchingModel, dataloader: DataLoader, num_epochs: int = 100, save_path: str = "models"):
    """Train the flow matching model"""
    print("🚀 Starting training...")
    
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        num_batches = 0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            loss = model.train_step(batch)
            epoch_loss += loss
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")
        
        # Save model every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.save_model(save_path / f"flow_matching_epoch_{epoch+1}.pth")
    
    # Save final model
    model.save_model(save_path / "flow_matching_final.pth")
    
    # Plot loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(save_path / "training_loss.png")
    plt.close()
    
    print("✅ Training completed!")

if __name__ == "__main__":
    # Configuration
    data_root = "processed_data"
    image_size = 128
    batch_size = 16
    num_epochs = 50
    
    # Create dataset
    dataset = FingerprintDataset(data_root, image_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    
    # Initialize model
    model = FlowMatchingModel(image_size)
    
    # Train model
    train_model(model, dataloader, num_epochs)
    
    # Generate samples
    print("�� Generating samples...")
    samples = model.generate(num_samples=4, num_steps=50)
    
    # Save samples
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    for i, sample in enumerate(samples):
        sample_img = sample.permute(1, 2, 0).cpu().numpy()
        sample_img = np.clip(sample_img, 0, 1)
        sample_img = (sample_img * 255).astype(np.uint8)
        
        cv2.imwrite(str(output_dir / f"generated_fingerprint_{i}.png"), 
                   cv2.cvtColor(sample_img, cv2.COLOR_RGB2BGR))
    
    print("Generation completed!")