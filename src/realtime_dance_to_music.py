import argparse
import os
import shutil
import subprocess
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
import soundfile as sf


class EmotionState:
    def __init__(self):
        self._lock = threading.Lock()
        self._valence = 0.5
        self._arousal = 0.3

    def update(self, valence, arousal):
        with self._lock:
            self._valence = float(valence)
            self._arousal = float(arousal)

    def get(self):
        with self._lock:
            return self._valence, self._arousal


class RecordBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._chunks = []

    def add(self, chunk):
        with self._lock:
            self._chunks.append(chunk)

    def to_array(self):
        with self._lock:
            if not self._chunks:
                return np.empty((0, 2), dtype=np.float32)
            return np.concatenate(self._chunks, axis=0)


class RealTimeSynth:
    def __init__(self, state, sample_rate=44100, block_size=1024, record_buffer=None):
        self.state = state
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.sample_index = 0
        self.lp_state = 0.0
        cutoff_hz = 1800.0
        self.lp_alpha = np.exp(-2.0 * np.pi * cutoff_hz / self.sample_rate)
        self.prev_freq = 220.0
        self.reverb_buffer = np.zeros(int(self.sample_rate * 0.6), dtype=np.float32)
        self.reverb_index = 0
        self.wobble_phase = 0.0
        self.record_buffer = record_buffer
        self.stream = None

    def start(self):
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            blocksize=self.block_size,
            callback=self._callback,
        )
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _callback(self, outdata, frames, time_info, status):
        valence, arousal = self.state.get()
        valence = np.clip(valence, 0.0, 1.0)
        arousal = np.clip(arousal, 0.0, 1.0)

        tempo = 45 + arousal * 35.0
        step_seconds = max(0.5, 60.0 / tempo)
        step_samples = int(step_seconds * self.sample_rate)
        if step_samples <= 0:
            step_samples = int(0.25 * self.sample_rate)

        scale = [0, 4, 7, 11] if valence >= 0.5 else [0, 3, 7, 10]
        base_freq = 180.0 + valence * 120.0

        t = (np.arange(frames) + self.sample_index) / self.sample_rate
        note_phase = ((self.sample_index + np.arange(frames)) % step_samples) / step_samples
        attack = np.clip(note_phase * 2.0, 0.0, 1.0)
        release = np.clip((1.0 - note_phase) * 2.0, 0.0, 1.0)
        envelope = np.minimum(attack, release)
        envelope = 0.25 + 0.75 * envelope

        step_index = (self.sample_index // step_samples) % len(scale)
        degree = scale[step_index]
        chord_degrees = [degree, degree + 4 if valence >= 0.5 else degree + 3, degree + 7]
        freqs = [base_freq * (2 ** (d / 12)) for d in chord_degrees]

        wobble_rate = 0.12 + 0.18 * arousal
        wobble = 1.0 + 0.004 * np.sin(2 * np.pi * wobble_rate * t)

        detune = 0.997 + 0.004 * np.sin(2 * np.pi * 0.07 * t)
        pad = (
            0.55 * np.sin(2 * np.pi * freqs[0] * t * wobble)
            + 0.35 * np.sin(2 * np.pi * freqs[1] * t * detune)
            + 0.25 * np.sin(2 * np.pi * freqs[2] * t * wobble)
        )

        lead_freq = freqs[0] * 2 ** (7 / 12)
        glide = np.linspace(self.prev_freq, lead_freq, frames)
        self.prev_freq = lead_freq
        lead = np.sin(2 * np.pi * glide * t * wobble)
        lead = 0.5 * lead + 0.2 * np.sin(2 * np.pi * glide * 0.5 * t * wobble)

        tone = 0.82 * pad + 0.18 * lead
        amplitude = 0.06 + arousal * 0.08

        hiss = (np.random.rand(frames) * 2 - 1) * 0.006
        signal = amplitude * envelope * tone + hiss
        wet = np.empty_like(signal)
        for i, x in enumerate(signal):
            delayed = self.reverb_buffer[self.reverb_index]
            wet[i] = x + 0.38 * delayed
            self.reverb_buffer[self.reverb_index] = wet[i] * 0.6
            self.reverb_index = (self.reverb_index + 1) % self.reverb_buffer.size
        signal = wet
        smooth = np.empty_like(signal)
        y = self.lp_state
        alpha = self.lp_alpha
        for i, x in enumerate(signal):
            y = alpha * y + (1.0 - alpha) * x
            smooth[i] = y
        self.lp_state = y
        signal = smooth
        stereo = np.column_stack([signal, signal]).astype(np.float32)
        if self.record_buffer is not None:
            self.record_buffer.add(stereo.copy())
        outdata[:] = stereo
        self.sample_index += frames


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def compute_valence_arousal(landmarks, prev_landmarks, dt):
    left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_elbow = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value]
    right_elbow = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value]
    left_wrist = landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value]
    right_wrist = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value]
    left_hip = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value]
    left_ankle = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value]
    right_ankle = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value]

    shoulder_width = _dist(left_shoulder, right_shoulder) + 1e-6
    hip_center = (left_hip + right_hip) / 2
    shoulder_center = (left_shoulder + right_shoulder) / 2
    torso_height = abs(hip_center[1] - shoulder_center[1]) + 1e-6

    wrist_open = _dist(left_wrist, right_wrist) / shoulder_width
    elbow_open = _dist(left_elbow, right_elbow) / shoulder_width
    openness = (wrist_open + elbow_open) / 2
    openness_norm = np.clip((openness - 0.3) / 1.2, 0.0, 1.0)

    left_arm_height = (hip_center[1] - left_wrist[1]) / torso_height
    right_arm_height = (hip_center[1] - right_wrist[1]) / torso_height
    arm_height = np.clip((left_arm_height + right_arm_height) / 2, 0.0, 1.2)
    arm_height_norm = np.clip(arm_height, 0.0, 1.0)

    energy = 0.0
    if prev_landmarks is not None and dt > 0:
        prev_left_wrist = prev_landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value]
        prev_right_wrist = prev_landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value]
        prev_left_ankle = prev_landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value]
        prev_right_ankle = prev_landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value]

        wrist_vel = (_dist(left_wrist, prev_left_wrist) + _dist(right_wrist, prev_right_wrist)) / (2 * dt)
        ankle_vel = (_dist(left_ankle, prev_left_ankle) + _dist(right_ankle, prev_right_ankle)) / (2 * dt)
        raw_energy = (wrist_vel + ankle_vel) / 2
        energy = np.clip(raw_energy * 3.5, 0.0, 1.0)

    valence = 0.55 * openness_norm + 0.45 * arm_height_norm
    arousal = 0.65 * energy + 0.35 * openness_norm
    return float(valence), float(arousal)


def main():
    parser = argparse.ArgumentParser(description="Real-time dance to music demo using pose estimation.")
    parser.add_argument("--video", required=True, help="Path to a dance video file.")
    parser.add_argument("--output", help="Optional WAV output path for the generated music.")
    parser.add_argument("--mux-output", help="Optional MP4 output path with generated audio muxed into the video.")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio output.")
    parser.add_argument("--no-display", action="store_true", help="Disable video display window.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    state = EmotionState()
    record_buffer = RecordBuffer() if args.output else None
    synth = RealTimeSynth(state, record_buffer=record_buffer)
    if not args.no_audio:
        synth.start()

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False)
    prev_time = time.time()
    prev_landmarks = None
    smooth_valence = 0.5
    smooth_arousal = 0.3

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            now = time.time()
            dt = now - prev_time
            prev_time = now

            if result.pose_landmarks:
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_landmarks.landmark])
                valence, arousal = compute_valence_arousal(landmarks, prev_landmarks, dt)
                prev_landmarks = landmarks

                smooth_valence = 0.85 * smooth_valence + 0.15 * valence
                smooth_arousal = 0.85 * smooth_arousal + 0.15 * arousal
                state.update(smooth_valence, smooth_arousal)

                if not args.no_display:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS
                    )

            if not args.no_display:
                cv2.putText(
                    frame,
                    f"Valence: {smooth_valence:.2f}  Arousal: {smooth_arousal:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (30, 30, 200),
                    2,
                )
                cv2.imshow("Dance to Music", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        pose.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        synth.stop()
        if args.output and record_buffer is not None:
            audio = record_buffer.to_array()
            if audio.size > 0:
                output_dir = os.path.dirname(args.output)
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                sf.write(args.output, audio, synth.sample_rate)
                print(f"Saved generated audio to {args.output}")
                if args.mux_output:
                    mux_dir = os.path.dirname(args.mux_output)
                    if mux_dir:
                        os.makedirs(mux_dir, exist_ok=True)
                    ffmpeg_path = shutil.which("ffmpeg")
                    if not ffmpeg_path:
                        print("ffmpeg not found; skipping mux output.")
                        return
                    cmd = [
                        ffmpeg_path,
                        "-y",
                        "-i",
                        args.video,
                        "-i",
                        args.output,
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-shortest",
                        args.mux_output,
                    ]
                    subprocess.run(cmd, check=True)
                    print(f"Saved muxed video to {args.mux_output}")


if __name__ == "__main__":
    main()
