#!/usr/bin/env python3
"""Debug script to check mHC equivalence."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.conversion import load_mhc_model
from src.sinkhorn import sinkhorn_knopp
import math


def debug_mhc_coefficients():
    """Debug the mHC coefficient values."""
    print("=" * 60)
    print("Debugging mHC Coefficient Initialization")
    print("=" * 60)
    
    # Load mHC model
    print("\nLoading mHC model...")
    mhc_model, tokenizer = load_mhc_model("./qwen3-mhc", device="cpu")
    
    # Check first layer's mHC attention
    layer = mhc_model.model.layers[0]
    mhc_attn = layer.mhc_attn
    
    print("\n--- Layer 0 Attention mHC Parameters ---")
    
    # Alpha values
    print(f"\nalpha_pre:  {mhc_attn.alpha_pre.item():.6f} (expected: 0.01)")
    print(f"alpha_post: {mhc_attn.alpha_post.item():.6f} (expected: 0.01)")
    print(f"alpha_res:  {mhc_attn.alpha_res.item():.6f} (expected: 0.01)")
    
    # b_pre
    b_pre_expected = math.log(1.0 / 3.0)
    print(f"\nb_pre: {mhc_attn.b_pre.squeeze().tolist()}")
    print(f"Expected: [{b_pre_expected:.4f}] * 4 = {[b_pre_expected]*4}")
    
    # After sigmoid
    h_pre = torch.sigmoid(mhc_attn.b_pre)
    print(f"sigmoid(b_pre): {h_pre.squeeze().tolist()}")
    print(f"Expected: [0.25] * 4")
    
    # b_post
    print(f"\nb_post: {mhc_attn.b_post.squeeze().tolist()}")
    print(f"Expected: [0, 0, 0, 0]")
    
    # After 2*sigmoid
    h_post = 2.0 * torch.sigmoid(mhc_attn.b_post)
    print(f"2*sigmoid(b_post): {h_post.squeeze().tolist()}")
    print(f"Expected: [1.0] * 4")
    
    # b_res
    print(f"\nb_res diagonal: {[mhc_attn.b_res[0,0,i,i].item() for i in range(4)]}")
    print(f"Expected: [20, 20, 20, 20]")
    
    # After Sinkhorn
    h_res = sinkhorn_knopp(mhc_attn.b_res)
    print(f"\nH_res after Sinkhorn:\n{h_res.squeeze()}")
    print(f"Expected: identity matrix")
    
    # phi weights should be zero
    print(f"\nphi_pre max abs: {mhc_attn.phi_pre.weight.abs().max().item():.6e}")
    print(f"phi_post max abs: {mhc_attn.phi_post.weight.abs().max().item():.6e}")
    print(f"phi_res max abs: {mhc_attn.phi_res.weight.abs().max().item():.6e}")
    print("Expected: all ~0")


def debug_forward_pass():
    """Debug a single forward pass."""
    print("\n" + "=" * 60)
    print("Debugging Forward Pass")
    print("=" * 60)
    
    # Load models
    print("\nLoading models...")
    original_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B",
        torch_dtype=torch.float32,  # Use float32 for debugging
        device_map="cpu",
        trust_remote_code=True,
    )
    
    mhc_model, tokenizer = load_mhc_model("./qwen3-mhc", device="cpu", torch_dtype=torch.float32)
    
    original_model.eval()
    mhc_model.eval()
    
    # Simple input
    text = "Hello"
    inputs = tokenizer(text, return_tensors="pt")
    
    print(f"\nInput: '{text}'")
    print(f"Input IDs: {inputs['input_ids']}")
    
    with torch.no_grad():
        # Get embeddings
        orig_embeds = original_model.model.embed_tokens(inputs['input_ids'])
        mhc_embeds = mhc_model.model.embed_tokens(inputs['input_ids'])
        
        print(f"\nEmbedding diff: {(orig_embeds - mhc_embeds).abs().max().item():.6e}")
        
        # Check stream expansion
        expanded = mhc_model.model.stream_expand(mhc_embeds)
        print(f"Expanded shape: {expanded.shape}")
        
        # Check all streams are identical
        stream_diffs = []
        for i in range(1, 4):
            diff = (expanded[:, :, 0, :] - expanded[:, :, i, :]).abs().max().item()
            stream_diffs.append(diff)
        print(f"Stream differences from stream 0: {stream_diffs}")
        
        # Full forward pass
        orig_out = original_model(**inputs)
        mhc_out = mhc_model(**inputs)
        
        orig_logits = orig_out.logits
        mhc_logits = mhc_out.logits
        
        print(f"\nOriginal logits shape: {orig_logits.shape}")
        print(f"mHC logits shape: {mhc_logits.shape}")
        
        diff = (orig_logits - mhc_logits).abs()
        print(f"\nLogit difference:")
        print(f"  Max: {diff.max().item():.6e}")
        print(f"  Mean: {diff.mean().item():.6e}")
        print(f"  Std: {diff.std().item():.6e}")
        
        # Check where the difference is largest
        max_idx = diff.argmax()
        print(f"  Max at index: {max_idx.item()}")
        
        # Compare a few logit values
        print(f"\nSample logits comparison (first 5):")
        print(f"  Original: {orig_logits[0, 0, :5].tolist()}")
        print(f"  mHC:      {mhc_logits[0, 0, :5].tolist()}")


if __name__ == "__main__":
    debug_mhc_coefficients()
    debug_forward_pass()
