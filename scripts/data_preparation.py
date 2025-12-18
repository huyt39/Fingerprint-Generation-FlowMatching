import zipfile
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import yaml

def extract_zip_files(data_root, target_year="2009"):
    print(f"Extracting zip files for year {target_year} only...")
    
    data_path = Path(data_root)
    extracted_count = 0
    
    
    year_dir = data_path / target_year
    if not year_dir.exists():
        print(f"Year directory {target_year} not found at {year_dir}")
        return
    
    print(f"Processing year: {year_dir.name}")
    
    
    zip_files = list(year_dir.rglob("*.zip"))
    
    for zip_file in tqdm(zip_files, desc=f"Extracting {year_dir.name}"):
        try:
            extract_dir = zip_file.parent / zip_file.stem
            if not extract_dir.exists():
                with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                extracted_count += 1
        except Exception as e:
            print(f"Error extracting {zip_file}: {e}")
    
    print(f"Extracted {extracted_count} zip files")

def process_images(data_root, output_root, image_size=128, target_year="2009"):
    """Process and resize images - reads from original location, only for target year"""
    print(f"Processing images from original data for year {target_year} only...")
    
    data_path = Path(data_root)
    output_path = Path(output_root)
    
    
    (output_path / "train" / "real").mkdir(parents=True, exist_ok=True)
    (output_path / "train" / "fake").mkdir(parents=True, exist_ok=True)
    
    # Sensor mapping for real/fake classification
    real_sensors = {
        'Biometrika', 'CrossMatch', 'Digital', 'Italdata', 'Sagem', 'Hi_Scan', 'GreenBit', 'Digital_Persona'
    }
    fake_sensors = {'Swipe', 'Time_Series'}
    
    processed_count = 0
    
    
    year_dir = data_path / target_year
    if not year_dir.exists():
        print(f"Year directory {target_year} not found at {year_dir}")
        return
    
   
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(year_dir.rglob(ext))
    
    print(f"Found {len(image_files)} images to process for year {target_year}")
    
    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            # Determine if real or fake based on path
            path_str = str(img_path)
            is_real = any(sensor in path_str for sensor in real_sensors)
            is_fake = any(sensor in path_str for sensor in fake_sensors)
            
            if not (is_real or is_fake):
                continue  # Skip unknown sensors
            
            # Load and process image
            image = cv2.imread(str(img_path))
            if image is None:
                continue
                
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize
            image = cv2.resize(image, (image_size, image_size))
            
            # Determine output path
            if is_real:
                output_file = output_path / "train" / "real" / f"{img_path.stem}.png"
            else:
                output_file = output_path / "train" / "fake" / f"{img_path.stem}.png"
            
            # Save processed image
            cv2.imwrite(str(output_file), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"Processed {processed_count} images")

def create_dataset_info(output_root):
    """Create dataset info file"""
    print(" Creating dataset info...")
    
    output_path = Path(output_root)
    
    # Count images
    real_images = list((output_path / "train" / "real").rglob("*.png"))
    fake_images = list((output_path / "train" / "fake").rglob("*.png"))
    
    total_images = len(real_images) + len(fake_images)
    
    # Create info
    info = {
        'total_images': total_images,
        'train': {
            'real': len(real_images),
            'fake': len(fake_images)
        },
        'image_size': 128,
        'format': 'PNG',
        'source_data': 'Original LivDet dataset (not copied)'
    }
    
    # Save info
    with open(output_path / "dataset_info.yaml", 'w') as f:
        yaml.dump(info, f, default_flow_style=False)
    
    print(f"Dataset info created:")
    print(f"   Total images: {total_images}")
    print(f"   Real: {len(real_images)}")
    print(f"   Fake: {len(fake_images)}")

def main():
    """Main function"""
    print("Data Preparation for LivDet2009 Fingerprint Dataset")
    print("Reading from original data location (no copying)")
    print("="*60)
    
    
    data_root = "../../In_workspace/data/PAD/LivDet2009"  
    output_root = "processed_data"   # Output in current project
    image_size = 128
    target_year = "2009"  
    
    # Check if data exists
    if not Path(data_root).exists():
        print(f"Data not found at {data_root}")
        print("Please check the path to your LivDet2009 folder!")
        return
    
    
    extract_zip_files(data_root, target_year)
    
    
    process_images(data_root, output_root, image_size, target_year)
    
    # Create dataset info
    create_dataset_info(output_root)
    
    print("\nData preparation completed!")
    print(f"Processed data saved to: {output_root}/")
    print(f"Original data remains untouched at: {data_root}")

if __name__ == "__main__":
    main()