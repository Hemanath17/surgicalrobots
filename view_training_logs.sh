#!/bin/bash
# Real-time training log viewer for GauzeRetrieve-v0

LOG_DIR="exp_local/GauzeRetrieve-v0/DEX-BlackDROPS/d100/s1_blackdrops"
TRAIN_CSV="${LOG_DIR}/train.csv"

if [ ! -f "$TRAIN_CSV" ]; then
    echo "Training log not found at: $TRAIN_CSV"
    exit 1
fi

echo "=== Real-time Training Log Viewer ==="
echo "Watching: $TRAIN_CSV"
echo "Press Ctrl+C to stop"
echo ""

# Function to display latest log entry
show_latest() {
    tail -1 "$TRAIN_CSV" | awk -F',' '{
        printf "\033[2J\033[H"  # Clear screen
        printf "=== TRAINING STATUS ===\n"
        printf "Episode: %s\n", $14
        printf "Step: %s / 100,001 (%.1f%%)\n", $21, ($21/100001)*100
        printf "Success Rate: %.0f%%\n", $16*100
        printf "Episode Reward: %.2f\n", $15
        printf "Episode Length: %s\n", $13
        printf "FPS: %.2f\n", $17
        printf "Total Time: %.1f minutes\n", $22/60
        printf "\n=== METRICS ===\n"
        printf "Uncertainty Weight: %.4f\n", $25
        printf "Aux Weight: %.4f\n", $6
        printf "Actor Loss: %.4f\n", $3
        printf "Critic Loss: %.8f\n", $8
        printf "Q-Value: %.4f\n", $11
        printf "\n=== RECENT SUCCESS RATES (Last 10) ===\n"
    }'
}

# Watch the file and update every 2 seconds
while true; do
    if [ -f "$TRAIN_CSV" ]; then
        show_latest
        # Show last 10 success rates
        tail -10 "$TRAIN_CSV" | awk -F',' '{printf "Ep %4s: SR=%.0f%%, Reward=%6.1f\n", $14, $16*100, $15}'
    fi
    sleep 2
done
