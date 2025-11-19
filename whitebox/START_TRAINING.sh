#!/bin/bash
# Start training with minimal intervention WhiteBox configuration

cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

echo "=========================================="
echo "Starting DEX-BlackDROPS-WhiteBox Training"
echo "Configuration: Minimal Intervention"
echo "=========================================="
echo ""
echo "WhiteBox Settings:"
echo "  - Enabled: true"
echo "  - Physics Weight: 0.005 (minimal)"
echo "  - Disables at: Episode ~100"
echo "  - Violation Threshold: 0.08m (extreme cases only)"
echo "  - Kinematics: Disabled"
echo ""
echo "Target: 85%+ Mean Success Rate"
echo ""

# Start training (2000 episodes = 100,000 steps)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=2

echo ""
echo "Training completed!"
echo "Check results: exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/"

