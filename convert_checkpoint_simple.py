#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple script to convert distributed checkpoint to safetensors"""

import argparse
import os
import sys
import torch
import torch.distributed.checkpoint as dcp

# Add fla to path to access retnet model
sys.path.insert(0, '/home/ubuntu/flash-linear-attention')
import fla  # noqa

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def load_distributed_checkpoint(checkpoint_dir, model):
    """Load distributed checkpoint into model"""
    state_dict = {
        "model": model.state_dict()
    }
    
    # Use PyTorch DCP to load the checkpoint
    dcp.load(
        state_dict=state_dict,
        checkpoint_id=checkpoint_dir,
    )
    
    return state_dict["model"]


def convert_checkpoint(checkpoint_dir, output_dir, config_path, tokenizer_path):
    """Convert checkpoint to HuggingFace format with safetensors"""
    
    print(f"Loading config from {config_path}")
    config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
    
    print(f"Loading tokenizer from {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    print(f"Initializing model from config")
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    
    print(f"Loading checkpoint from {checkpoint_dir}")
    try:
        # Try loading with DCP
        state_dict = load_distributed_checkpoint(checkpoint_dir, model)
        model.load_state_dict(state_dict, strict=False)
    except Exception as e:
        print(f"DCP loading failed: {e}")
        print("Trying alternative method...")
        
        # Alternative: try loading the raw distcp file
        distcp_file = os.path.join(checkpoint_dir, "__0_0.distcp")
        if os.path.exists(distcp_file):
            print(f"Loading from {distcp_file}")
            checkpoint_data = torch.load(distcp_file, map_location='cpu', weights_only=False)
            
            # Extract model state dict
            if isinstance(checkpoint_data, dict):
                if "model" in checkpoint_data:
                    state_dict = checkpoint_data["model"]
                elif "state_dict" in checkpoint_data:
                    state_dict = checkpoint_data["state_dict"]
                else:
                    state_dict = checkpoint_data
                
                model.load_state_dict(state_dict, strict=False)
            else:
                raise ValueError(f"Unexpected checkpoint format: {type(checkpoint_data)}")
    
    print(f"Saving model to {output_dir} with safetensors format")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save with safetensors
    model.save_pretrained(output_dir, safe_serialization=True)
    
    # Save config and tokenizer
    config.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"✓ Conversion complete! Model saved to {output_dir}")
    print(f"  - Model weights: {output_dir}/model.safetensors")
    print(f"  - Config: {output_dir}/config.json")
    print(f"  - Tokenizer: {output_dir}/tokenizer.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert checkpoint to safetensors")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--config", type=str, required=True, help="Config file path")
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer directory")
    
    args = parser.parse_args()
    
    convert_checkpoint(
        checkpoint_dir=args.checkpoint,
        output_dir=args.output,
        config_path=args.config,
        tokenizer_path=args.tokenizer
    )
