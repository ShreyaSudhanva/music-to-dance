# dance_to_music
Generate real-time, lo-fi chill music from dance video by estimating valence and arousal from body motion.

## Project overview
This project analyzes dance movement in a pre-recorded video and synthesizes live music that follows the performer’s
energy and openness.

- Input: a dance video file (e.g. `dance.mp4`)
- Output: live synthesized music, optionally saved to a WAV file
- Mapping: open, expansive, energetic moves push music toward higher valence/arousal; closed, low-energy poses lower both

## How it works
1. Pose estimation: MediaPipe Pose extracts landmarks per frame.
2. Features: openness, arm height, and velocity form a motion profile.
3. Emotion mapping: features are mapped to valence (mood) and arousal (energy), then smoothed.
4. Synth engine: a warm pad + soft lead are generated in real time; tempo, chord choice, and timbre follow valence/arousal.

## Requirements
Python 3.10+ is required (MediaPipe does not publish macOS wheels for Python 3.9).

## Setup
```sh
pip install -r requirements.txt
```

## Run the demo
```sh
python src/realtime_dance_to_music.py --video /path/to/your/dance_video.mp4
```

Press `q` to quit the window.

## Save the generated music to a file
```sh
python src/realtime_dance_to_music.py \
  --video /path/to/your/dance_video.mp4 \
  --output outputs/dance_generated.wav
```

## Save a video with the generated audio (ffmpeg required)
```sh
python src/realtime_dance_to_music.py \
  --video /path/to/your/dance_video.mp4 \
  --output outputs/dance_generated.wav \
  --mux-output outputs/dance_with_music.mp4
```

## Conda setup (recommended on macOS)
```sh
conda create -n dance python=3.10 -y
conda activate dance
pip install -r requirements.txt
python src/realtime_dance_to_music.py --video /path/to/your/dance_video.mp4
```

## Data
- `data/trimmed_audio` contains audio clips (optional reference material).
- `dance.mp4` can be used as the demo input.

## Troubleshooting
- If the window closes immediately, the video may not be readable. Verify the file path and codec.
- If audio is muted, ensure your output device is active and not used by another app.
- If you see MediaPipe install errors, confirm you are using Python 3.10+.
