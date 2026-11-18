#!/bin/bash
#SBATCH --job-name=tacjepa-smoke-base
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=/fs/gamma-scratch/glcai/tac_jepa_ac/logs/%x-%j.out
source /nfshomes/glcai/tac_jepa_ac/scripts/nexus/common.sbatch.inc
echo "== vulkan discovery"
ls -la /etc/vulkan/icd.d /usr/share/vulkan/icd.d 2>&1 || true
find /etc /usr/share /usr/lib64 /usr/lib -maxdepth 3 -name "nvidia_icd*.json" 2>/dev/null || true
ldconfig -p | grep -E "libGLX_nvidia|libnvidia-vulkan|libvulkan" || true
cat "$VK_ICD_FILENAMES" || true
echo "== gymtorch build"
python -c "import isaacgym; from isaacgym import gymtorch; print('gymtorch OK')"
echo "== tactile-jepa adapter"
python smoke_test_tactile_jepa.py --steps 120
echo "== xela env smoke"
python smoke_test_xela.py --num_envs 8 --steps 150
echo "== camera render smoke"
python smoke_test_render.py --num_envs 2 --steps 90 --out_dir "$TACJEPA_WORK/videos/smoke"
echo "== ALL BASE SMOKE TESTS PASSED"
