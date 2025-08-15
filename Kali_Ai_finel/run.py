#!/usr/bin/env python3
"""
Master run script for the Kali AI.
This script ensures the model is trained and then starts the CLI.
"""

import os
import subprocess
import sys

def check_model_trained():
    """Check if the model has been trained."""
    model_path = "./trained_model/pytorch_model.bin"
    return os.path.exists(model_path)

def train_model():
    """Run the training script."""
    print("Model not found. Starting training process...")
    try:
        subprocess.run([sys.executable, "train_fixed.py"], check=True)
        print("Training completed successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error during training: {e}")
        print("Please check the errors above and try again.")
        exit()
    except FileNotFoundError:
        print("Error: train_fixed.py not found.")
        exit()

def start_cli():
    """Start the command-line interface."""
    print("Starting the Kali AI CLI...")
    try:
        subprocess.run([sys.executable, "cli.py"])
    except FileNotFoundError:
        print("Error: cli.py not found.")

if __name__ == "__main__":
    if not check_model_trained():
        train_model()
    
    start_cli()
