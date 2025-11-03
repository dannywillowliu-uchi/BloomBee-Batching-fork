#!/usr/bin/env python3
"""
Comprehensive batch inference throughput test
Tests batch sizes from 1 to 128 and sequence lengths from 10 to 200
"""

import argparse
import time
import json
import csv
from pathlib import Path
from typing import Dict, List, Tuple
import logging
import signal
from contextlib import contextmanager

import torch
from hivemind.utils.logging import get_logger
from transformers import AutoTokenizer

from bloombee import AutoDistributedModelForCausalLM
from bloombee.constants import DTYPE_MAP

logger = get_logger()


@contextmanager
def timeout_context(seconds):
    """Context manager for timeout handling"""
    def timeout_handler(signum, frame):
        raise TimeoutError(f"Operation timed out after {seconds} seconds")
    
    # Set signal handler
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        # Restore old handler and cancel alarm
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

logging.basicConfig(
    level=logging.WARNING,  # Reduce noise
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_configuration(
    model: AutoDistributedModelForCausalLM,
    tokenizer: AutoTokenizer,
    batch_size: int,
    seq_len: int,
    warmup_steps: int = 2,
    generation_timeout: int = 300,  # 5 minutes per test max
) -> Dict:
    """Test a single batch_size x seq_len configuration"""
    try:
        # Create prompts
        prompts = [
            f"Batch {i}: Once upon a time" if i % 2 == 0 else f"Batch {i}: In a galaxy far away"
            for i in range(batch_size)
        ]
        
        # Tokenize
        input_ids = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)["input_ids"]
        prompt_length = input_ids.shape[1]
        
        # Warmup
        for _ in range(warmup_steps):
            with model.transformer.h.inference_session(max_length=prompt_length + seq_len) as session:
                _ = model.generate(input_ids, max_new_tokens=1, session=session)
        
        # Actual test - measure only generation time (excluding session setup)
        times = []
        generated_tokens_all = []  # Store tokens for all sequences in batch
        
        try:
            with model.transformer.h.inference_session(max_length=prompt_length + seq_len) as session:
                # Use timeout for entire generation sequence
                with timeout_context(generation_timeout):
                    for step in range(seq_len):
                        # Start timer right before generation call
                        gen_start = time.perf_counter()
                        
                        try:
                            # Use model.generate() instead of session.step() directly to match working benchmark
                            if step == 0:
                                outputs = model.generate(input_ids, max_new_tokens=1, session=session)
                            else:
                                outputs = model.generate(max_new_tokens=1, session=session)
                            
                            # Collect generated tokens for all sequences in batch
                            if outputs is not None and outputs.shape[0] > 0:
                                if step == 0:
                                    # Initialize storage for all sequences
                                    generated_tokens_all = [[] for _ in range(outputs.shape[0])]
                                
                                # Store tokens for all sequences
                                for batch_idx in range(outputs.shape[0]):
                                    last_token = outputs[batch_idx, -1].item()
                                    generated_tokens_all[batch_idx].append(last_token)
                                    
                                    # Log first few tokens for each sequence
                                    if step < 5:
                                        token_text = tokenizer.decode([last_token], skip_special_tokens=True)
                                        logger.info(f"Step {step}, batch[{batch_idx}]: Generated token '{token_text}' (id={last_token})")
                        except TimeoutError:
                            raise
                        except Exception as e:
                            logger.error(f"Error during generation step {step}: {e}")
                            raise
                        
                        # End timer right after generation completes
                        gen_end = time.perf_counter()
                        gen_time = gen_end - gen_start
                        times.append(gen_time)
                        
                        # Log progress for longer sequences
                        if seq_len > 20 and (step + 1) % 10 == 0:
                            logger.info(f"Progress: {step + 1}/{seq_len} tokens generated")
        except TimeoutError as e:
            logger.error(f"Generation timed out after {generation_timeout}s")
            return {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "success": False,
                "error": f"Timeout after {generation_timeout} seconds (completed {len(times)}/{seq_len} steps)",
                "tokens_per_second": 0,
                "effective_throughput": 0,
            }
        
        total_time = sum(times)
        avg_time_per_token = total_time / seq_len
        tokens_per_second = batch_size / avg_time_per_token if avg_time_per_token > 0 else 0
        
        # Decode and log full generated text for verification
        generated_texts = []
        logger.info(f"\n{'='*80}")
        logger.info(f"Generated Text for batch_size={batch_size}, seq_len={seq_len}")
        logger.info(f"{'='*80}")
        
        for batch_idx, tokens in enumerate(generated_tokens_all):
            # Combine prompt tokens with generated tokens
            full_token_ids = torch.cat([input_ids[batch_idx], torch.tensor(tokens)], dim=0)
            generated_text = tokenizer.decode(full_token_ids, skip_special_tokens=True)
            generated_texts.append(generated_text)
            
            logger.info(f"\nBatch {batch_idx} Full Text ({len(tokens)} tokens generated):")
            logger.info(f"{'-'*80}")
            logger.info(generated_text)
            logger.info(f"{'-'*80}")
        logger.info(f"{'='*80}\n")
        
        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "prompt_length": prompt_length,
            "total_time": total_time,
            "avg_time_per_token": avg_time_per_token,
            "tokens_per_second": tokens_per_second,
            "effective_throughput": tokens_per_second,
            "success": True,
            "error": None,
            "tokens_generated": len(generated_tokens_all[0]) if generated_tokens_all else 0,
            "first_tokens": generated_tokens_all[0][:10] if generated_tokens_all and len(generated_tokens_all) > 0 else [],
            "generated_texts": generated_texts,  # Store full generated texts
        }
    except Exception as e:
        logger.error(f"Error testing batch_size={batch_size}, seq_len={seq_len}: {e}")
        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "success": False,
            "error": str(e),
            "tokens_per_second": 0,
            "effective_throughput": 0,
        }


def run_comprehensive_test(
    model_name: str,
    initial_peers: List[str],
    torch_dtype: str,
    batch_sizes: List[int],
    seq_lens: List[int],
    output_file: str,
    warmup_steps: int = 2,
    generation_timeout: int = 300,
):
    """Run comprehensive test across all batch_size x seq_len combinations"""
    results = []
    total_combinations = len(batch_sizes) * len(seq_lens)
    current = 0
    
    print(f"\n{'='*80}")
    print(f"Comprehensive Batch Inference Throughput Test")
    print(f"{'='*80}")
    print(f"Model: {model_name}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Sequence lengths: {seq_lens}")
    print(f"Total combinations: {total_combinations}")
    print(f"{'='*80}\n")
    
    # Initialize model and tokenizer once
    print("Initializing model and tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoDistributedModelForCausalLM.from_pretrained(
            model_name,
            initial_peers=initial_peers,
            torch_dtype=DTYPE_MAP[torch_dtype],
            max_retries=3,
        )
        print("Model initialized successfully.\n")
    except Exception as e:
        print(f"ERROR: Failed to initialize model: {e}")
        return []
    
    for batch_size in batch_sizes:
        for seq_len in seq_lens:
            current += 1
            print(f"[{current}/{total_combinations}] Testing batch_size={batch_size}, seq_len={seq_len}...", end=" ", flush=True)
            
            result = test_configuration(
                model=model,
                tokenizer=tokenizer,
                batch_size=batch_size,
                seq_len=seq_len,
                warmup_steps=warmup_steps,
                generation_timeout=generation_timeout,
            )
            
            results.append(result)
            
            if result["success"]:
                print(f"✓ {result['tokens_per_second']:.2f} tokens/sec "
                      f"({result['effective_throughput']:.2f} effective throughput)")
                # Print generated text preview
                if "generated_texts" in result and result["generated_texts"]:
                    print(f"   Generated text preview:")
                    for idx, text in enumerate(result["generated_texts"]):
                        preview = text[:100] + "..." if len(text) > 100 else text
                        preview = preview.replace(chr(10), ' ').replace(chr(13), ' ')  # Remove newlines
                        print(f"     Batch[{idx}]: {preview}")
            else:
                error_msg = result.get('error', 'Unknown error')
                # Check if it's a batch size capacity error
                if "exceeds server capacity" in error_msg or "AllocationFailed" in error_msg:
                    print(f"✗ SKIPPED: Server batch_size too small (requires --batch_size >= {batch_size})")
                else:
                    print(f"✗ FAILED: {error_msg}")
            
            # Small delay between tests
            time.sleep(0.5)
    
    # Save results
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON
    json_path = output_path.with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {json_path}")
    
    # Save as CSV
    csv_path = output_path.with_suffix('.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            "batch_size", "seq_len", "prompt_length", "total_time",
            "avg_time_per_token", "tokens_per_second", "effective_throughput",
            "success", "error", "tokens_generated", "first_tokens", "generated_texts"
        ])
        writer.writeheader()
        for r in results:
            # Convert first_tokens list to string for CSV
            r_copy = r.copy()
            if "first_tokens" in r_copy and isinstance(r_copy["first_tokens"], list):
                r_copy["first_tokens"] = ",".join(map(str, r_copy["first_tokens"]))
            # Convert generated_texts list to JSON string for CSV
            if "generated_texts" in r_copy and isinstance(r_copy["generated_texts"], list):
                r_copy["generated_texts"] = json.dumps(r_copy["generated_texts"])
            writer.writerow(r_copy)
    print(f"CSV saved to: {csv_path}")
    
    # Print summary
    print(f"\n{'='*80}")
    print("Summary")
    print(f"{'='*80}")
    print(f"{'Batch Size':<12} {'Seq Len':<10} {'Tokens/sec':<15} {'Effective TPS':<15} {'Status':<10}")
    print(f"{'-'*80}")
    
    for r in results:
        status = "✓" if r["success"] else "✗"
        tokens_ps = f"{r['tokens_per_second']:.2f}" if r["success"] else "N/A"
        effective = f"{r['effective_throughput']:.2f}" if r["success"] else "N/A"
        print(f"{r['batch_size']:<12} {r['seq_len']:<10} {tokens_ps:<15} {effective:<15} {status:<10}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive batch inference throughput test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument("--initial_peers", type=str, nargs="+", required=True, help="Initial peers")
    parser.add_argument("--torch_dtype", type=str, default="float32", help="Torch dtype")
    parser.add_argument("--output", type=str, default="batch_throughput_results", help="Output file prefix")
    parser.add_argument("--warmup_steps", type=int, default=2, help="Warmup steps")
    parser.add_argument("--generation_timeout", type=int, default=300, help="Timeout per test in seconds (default: 300)")
    parser.add_argument("--batch_sizes", type=int, nargs="+", 
                        default=[1, 2, 4, 8, 16, 32, 64, 128],
                        help="Batch sizes to test")
    parser.add_argument("--seq_lens", type=int, nargs="+",
                        default=[10, 20, 50, 100, 200],
                        help="Sequence lengths to test")
    
    args = parser.parse_args()
    
    results = run_comprehensive_test(
        model_name=args.model,
        initial_peers=args.initial_peers,
        torch_dtype=args.torch_dtype,
        batch_sizes=args.batch_sizes,
        seq_lens=args.seq_lens,
        output_file=args.output,
        warmup_steps=args.warmup_steps,
        generation_timeout=args.generation_timeout,
    )
    
    return results


if __name__ == "__main__":
    main()

