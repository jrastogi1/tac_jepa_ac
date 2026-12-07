#!/usr/bin/env bash
#SBATCH --job-name=lewm-video
#SBATCH --partition=tron
#SBATCH --account=nexus
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/lewm-video-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output=${1:-runs/lewm-video-$SLURM_JOB_ID}
work=".cache/lewm-video-$SLURM_JOB_ID"
mkdir -p "$work"
export APPTAINERENV_TMPDIR="/workspace/$work"
if [[ ! -s $output/manifest.json ]]; then
    bash scripts/sim_python.sh scripts/capture_lewm_video_pair.py \
        runs/lewm-train-8505508/fresh-cem "$output" 162 163
fi
bash scripts/render_python.sh scripts/render_progress_policy_rollouts.py --output "$output" --subframes 8
.venv/bin/python scripts/render_progress_policy_rollouts.py --output "$output" --encode
ffmpeg=$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
"$ffmpeg" -hide_banner -loglevel error -i "$output/success.mp4" -i "$output/failure.mp4" \
    -filter_complex '[0:v][1:v]hstack=inputs=2' -c:v libx264 -crf 19 -pix_fmt yuv420p \
    -movflags +faststart "$output/lewm-60-degree-rollouts.mp4"
