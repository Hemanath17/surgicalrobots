#!/bin/bash
# Train DEX-BlackDROPS-WhiteBox for 2000 episodes (target: 85%+ SR)

cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

echo "=========================================="
echo "DEX-BlackDROPS-WhiteBox Training"
echo "Configuration: Minimal Intervention"
echo "Episodes: 2000 (100,000 steps)"
echo "Target: 85%+ Mean Success Rate"
echo "=========================================="
echo ""
echo "WhiteBox Settings:"
echo "  - Enabled: true"
echo "  - Physics Weight: 0.003 (minimal)"
echo "  - Disables at: Episode ~50"
echo "  - Violation Threshold: 0.08m (extreme cases only)"
echo "  - Kinematics: Disabled"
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
echo ""
echo "To check performance:"
echo "  python compare_whitebox.py --task NeedlePick-v0 --demo 100 --seed 2"

