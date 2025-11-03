#!/bin/bash
# Test comprehensive suite by restarting servers with different batch_size values
# This tests batch sizes in groups: 1-2, 4, 8, 16, 32, 64, 128

MODEL="huggyllama/llama-7b"
TORCH_DTYPE="float32"
SEQ_LENS="10 20 50"
WARMUP_STEPS=2
GENERATION_TIMEOUT=180

echo "==================================================================="
echo "Comprehensive Batch Test - Server Batch Size Phases"
echo "==================================================================="
echo "This script tests batch sizes by restarting servers with different"
echo "--batch_size values. Each phase tests all batch sizes up to the"
echo "server's configured batch_size."
echo ""
echo "Phases:"
echo "  1. Server batch_size=2  → Test batch_sizes: 1-2"
echo "  2. Server batch_size=4  → Test batch_sizes: 4"
echo "  3. Server batch_size=8  → Test batch_sizes: 8"
echo "  4. Server batch_size=16 → Test batch_sizes: 16"
echo "  5. Server batch_size=32 → Test batch_sizes: 32"
echo "  6. Server batch_size=64 → Test batch_sizes: 64"
echo "  7. Server batch_size=128 → Test batch_sizes: 128"
echo "==================================================================="
echo ""

# Function to test a specific server batch_size range
test_batch_size_range() {
    local SERVER_BATCH_SIZE=$1
    local TEST_BATCH_SIZES=$2
    local PHASE=$3
    
    echo ""
    echo "==================================================================="
    echo "Phase $PHASE: Testing with server --batch_size=$SERVER_BATCH_SIZE"
    echo "Test batch sizes: $TEST_BATCH_SIZES"
    echo "==================================================================="
    echo ""
    
    echo "Step 1: Restarting servers with --batch_size=$SERVER_BATCH_SIZE..."
    # Kill existing servers
    pkill -9 -f "run_server.*$MODEL" || true
    sleep 5
    
    # Start Server 1 (new swarm)
    echo "Starting Server 1 with --batch_size=$SERVER_BATCH_SIZE..."
    CUDA_VISIBLE_DEVICES=0 python -m bloombee.cli.run_server $MODEL \
        --num_blocks 32 --device cuda --torch_dtype float16 \
        --skip_reachability_check --new_swarm \
        --batch_size $SERVER_BATCH_SIZE > server1_phase${PHASE}.log 2>&1 &
    SERVER1_PID=$!
    
    echo "Waiting for Server 1 to initialize..."
    sleep 20
    
    # Extract Server 1 peer - try multiple times
    SERVER1_PEER=""
    for i in {1..10}; do
        # Extract peer from log - look for the actual peer address, not the log line
        SERVER1_PEER=$(grep -oE "/ip4/[0-9.]+/tcp/[0-9]+/p2p/[A-Za-z0-9]+" server1_phase${PHASE}.log 2>/dev/null | head -1)
        if [ -n "$SERVER1_PEER" ]; then
            break
        fi
        sleep 2
    done
    
    if [ -z "$SERVER1_PEER" ]; then
        echo "ERROR: Could not extract Server 1 peer after 30s. Check server1_phase${PHASE}.log"
        tail -20 server1_phase${PHASE}.log
        return 1
    fi
    
    # Clean up SERVER1_PEER - ensure it's just the peer address
    SERVER1_PEER=$(echo "$SERVER1_PEER" | grep -oE "/ip4/[0-9.]+/tcp/[0-9]+/p2p/[A-Za-z0-9]+" | head -1)
    echo "Server 1 peer: $SERVER1_PEER"
    
    # Start Server 2 (join swarm)
    echo "Starting Server 2 with --batch_size=$SERVER_BATCH_SIZE..."
    CUDA_VISIBLE_DEVICES=1 python -m bloombee.cli.run_server $MODEL \
        --block_indices 16:32 --device cuda --torch_dtype float16 \
        --skip_reachability_check \
        --batch_size $SERVER_BATCH_SIZE \
        --initial_peers "$SERVER1_PEER" > server2_phase${PHASE}.log 2>&1 &
    SERVER2_PID=$!
    
    echo "Waiting for Server 2 to initialize..."
    sleep 25
    
    echo "Servers started. Waiting for full initialization..."
    sleep 5
    
    # Run tests
    echo "Step 2: Running tests for batch_sizes: $TEST_BATCH_SIZES..."
    python comprehensive_batch_test.py \
        --model "$MODEL" \
        --initial_peers "$SERVER1_PEER" \
        --torch_dtype "$TORCH_DTYPE" \
        --batch_sizes $TEST_BATCH_SIZES \
        --seq_lens $SEQ_LENS \
        --output "comprehensive_batch_results_phase${PHASE}_batch${SERVER_BATCH_SIZE}" \
        --warmup_steps $WARMUP_STEPS \
        --generation_timeout $GENERATION_TIMEOUT \
        2>&1 | tee comprehensive_test_phase${PHASE}.log
    
    echo ""
    echo "Step 3: Extracting generated text from results..."
    python3 << PYEOF
import json
phase_num = ${PHASE}
batch_size_val = ${SERVER_BATCH_SIZE}
results_file = f"comprehensive_batch_results_phase{phase_num}_batch{batch_size_val}.json"
try:
    with open(results_file) as f:
        results = json.load(f)
    print(f"\n{'='*80}")
    print(f"Phase {phase_num} - Generated Text Verification")
    print(f"{'='*80}")
    for r in results:
        if r.get("success") and "generated_texts" in r:
            print(f"\nBatch Size: {r['batch_size']}, Seq Len: {r['seq_len']}")
            print(f"Throughput: {r['tokens_per_second']:.2f} tokens/sec")
            print(f"{'-'*80}")
            for idx, text in enumerate(r["generated_texts"]):
                print(f"Sequence {idx}:")
                print(text)
                print(f"{'-'*80}")
except Exception as e:
    print(f"Error reading results: {e}")
PYEOF
    
    echo ""
    echo "Phase $PHASE complete!"
    echo "Results: comprehensive_batch_results_phase${PHASE}_batch${SERVER_BATCH_SIZE}.json"
    echo ""
    
    # Save server peer for next phase (if any)
    echo "$SERVER1_PEER" > peers_phase${PHASE}.txt
}

# Run phases
PHASE=1
test_batch_size_range 2 "1 2" $PHASE

PHASE=2
test_batch_size_range 4 "4" $PHASE

PHASE=3
test_batch_size_range 8 "8" $PHASE

PHASE=4
test_batch_size_range 16 "16" $PHASE

PHASE=5
test_batch_size_range 32 "32" $PHASE

PHASE=6
test_batch_size_range 64 "64" $PHASE

PHASE=7
test_batch_size_range 128 "128" $PHASE

echo ""
echo "==================================================================="
echo "All phases complete!"
echo "==================================================================="
echo "Results files:"
ls -lh comprehensive_batch_results_phase*.json 2>/dev/null || echo "No results files found"
echo ""
echo "To merge results from all phases, use the JSON files."

