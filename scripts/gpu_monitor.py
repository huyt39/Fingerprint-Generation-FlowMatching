#!/usr/bin/env python3
"""
GPU Monitoring Script for Fingerprint Training
Monitors GPU usage, memory, and performance during training
"""

import subprocess
import time
import psutil
import GPUtil
from datetime import datetime
import argparse

def get_gpu_info():
    """Get GPU information using nvidia-smi"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        return result.stdout.strip().split('\n')
    except Exception as e:
        print(f"Error getting GPU info: {e}")
        return []

def get_system_info():
    """Get system information"""
    cpu_percent = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    return {
        'cpu_percent': cpu_percent,
        'memory_percent': memory.percent,
        'memory_used_gb': memory.used / (1024**3),
        'memory_total_gb': memory.total / (1024**3)
    }

def monitor_gpu(interval=5, duration=None):
    """Monitor GPU and system performance"""
    print("GPU and System Performance Monitor")
    print("=" * 50)
    print(f"Monitoring interval: {interval} seconds")
    if duration:
        print(f"Duration: {duration} seconds")
    print("=" * 50)
    
    start_time = time.time()
    iteration = 0
    
    try:
        while True:
            current_time = datetime.now().strftime("%H:%M:%S")
            iteration += 1
            
            # Get GPU info
            gpu_info = get_gpu_info()
            system_info = get_system_info()
            
            print(f"\n[{current_time}] Iteration {iteration}")
            print("-" * 30)
            
            # Print GPU information
            for gpu_line in gpu_info:
                if gpu_line.strip():
                    parts = gpu_line.split(', ')
                    if len(parts) >= 6:
                        gpu_id, name, util, mem_used, mem_total, temp = parts
                        print(f"GPU {gpu_id}: {name}")
                        print(f"  Utilization: {util}%")
                        print(f"  Memory: {mem_used}/{mem_total} MB")
                        print(f"  Temperature: {temp}°C")
            
            # Print system information
            print(f"System:")
            print(f"  CPU Usage: {system_info['cpu_percent']}%")
            print(f"  Memory Usage: {system_info['memory_percent']:.1f}%")
            print(f"  Memory: {system_info['memory_used_gb']:.1f}/{system_info['memory_total_gb']:.1f} GB")
            
            # Check if duration exceeded
            if duration and (time.time() - start_time) > duration:
                print(f"\nMonitoring completed after {duration} seconds")
                break
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")
    except Exception as e:
        print(f"Error during monitoring: {e}")

def main():
    parser = argparse.ArgumentParser(description='GPU Performance Monitor')
    parser.add_argument('--interval', type=int, default=5, 
                       help='Monitoring interval in seconds (default: 5)')
    parser.add_argument('--duration', type=int, default=None,
                       help='Monitoring duration in seconds (default: run indefinitely)')
    
    args = parser.parse_args()
    
    # Check if nvidia-smi is available
    try:
        subprocess.run(['nvidia-smi'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: nvidia-smi not found. Make sure NVIDIA drivers are installed.")
        return
    
    monitor_gpu(args.interval, args.duration)

if __name__ == "__main__":
    main() 