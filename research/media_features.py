"""Local feature extraction shared by benchmark collection and file inspection."""

import io
import re
import subprocess
from collections import Counter
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from collect import ffmpeg
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import find_peaks, stft

FEATURE_NAMES = {
    "images": (
        ["brightness", "contrast", "mean_gradient"],
        ["residual_peak", "residual_peak_tail"],
    ),
    "music": (["crest_factor", "centroid", "flatness"], ["peak_prominence", "peak_persistence"]),
    "video": (["brightness", "contrast", "frame_change"], ["residual_energy", "residual_change"]),
    "writing": (
        ["mean_word_length", "word_length_sd"],
        ["sentence_length_cv", "bigram_repetition"],
    ),
}

PROCESSING = {
    "images": "EXIF orientation; grayscale; 256x256 Lanczos; JPEG quality 75 for both classes",
    "music": "First 20 s; 48 kHz mono PCM; RMS-normalized; common STFT; source codecs retained",
    "video": "First 4 s; 4 fps; 64x64 grayscale raw frames; source codecs retained upstream",
    "writing": "First 45 English words; source-matched abstract triplets; lowercase tokenization",
}


def image_features(raw, *, local_residual=False):
    with Image.open(io.BytesIO(raw)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Image model supports still images only")
        frame = (
            ImageOps.exif_transpose(image).convert("L").resize((256, 256), Image.Resampling.LANCZOS)
        )
    with io.BytesIO() as buffer:
        frame.save(buffer, format="JPEG", quality=75)
        buffer.seek(0)
        with Image.open(buffer) as normalized:
            pixels = np.asarray(normalized, dtype=float) / 255
    edge = np.abs(np.diff(pixels, axis=0)).mean() + np.abs(np.diff(pixels, axis=1)).mean()
    residual = pixels - gaussian_filter(pixels, 1.2)
    window = np.hanning(256)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(residual * np.outer(window, window)))))
    excess = spectrum - median_filter(spectrum, size=7)
    coord = np.arange(-128, 128)
    # Exclude central frequencies, axes and the eight-pixel JPEG grid harmonics.
    valid = (np.abs(coord) > 5) & (np.abs((coord + 16) % 32 - 16) > 1)
    peaks = excess[np.ix_(valid, valid)]
    values = [pixels.mean(), pixels.std(), edge, peaks.max(), np.quantile(peaks, 0.999)]
    if local_residual:
        patches = residual.reshape(8, 32, 8, 32)
        energy = np.sqrt(np.mean(patches**2, axis=(1, 3)))
        values.extend(
            [
                energy.std(),
                np.quantile(energy, 0.90) - np.quantile(energy, 0.10),
                np.abs(np.diff(energy, axis=0)).mean() + np.abs(np.diff(energy, axis=1)).mean(),
            ]
        )
    return values


def decode(media, args):
    if isinstance(media, Path):
        return subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-threads",
                "1",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(media),
                *args,
                "pipe:1",
            ],
            check=True,
            capture_output=True,
            timeout=45,
        ).stdout
    return ffmpeg(media, args)


def music_features(media):
    audio = decode(media, ["-vn", "-ac", "1", "-ar", "48000", "-t", "20", "-f", "f32le"])
    samples = np.frombuffer(audio, dtype="<f4")
    if len(samples) < 960000:
        raise ValueError("Music model needs at least 20 seconds of audio")
    rms = np.sqrt(np.mean(samples**2))
    if rms < 1e-6:
        raise ValueError("Audio excerpt is silent")
    f, _, stft_rows = stft(
        samples / rms, fs=48000, nperseg=8192, noverlap=4096, boundary=None, padded=False
    )
    magnitudes = np.abs(stft_rows)
    spectrum = magnitudes.mean(axis=1) + 1e-9
    centroid = (f @ spectrum) / spectrum.sum()
    flatness = np.exp(np.log(spectrum).mean()) / spectrum.mean()
    db = 20 * np.log10(np.maximum(magnitudes, 1e-9))
    profile = np.median(db, axis=1)
    excess = profile - median_filter(profile, size=31)
    band = np.flatnonzero((f >= 5000) & (f <= 16000))
    peaks = band[find_peaks(excess[band])[0]]
    if not len(peaks) or excess[peaks].max() <= 0:
        return [np.max(np.abs(samples)) / rms, centroid, flatness, 0, 0]
    peak = peaks[np.argmax(excess[peaks])]
    nearby = np.median(db[peak - 15 : peak + 16], axis=0)
    return [
        np.max(np.abs(samples)) / rms,
        centroid,
        flatness,
        excess[peak],
        np.mean(db[peak] - nearby >= 3),
    ]


def video_features(media):
    data = decode(
        media,
        [
            "-an",
            "-vf",
            "fps=4,scale=64:64,format=gray",
            "-frames:v",
            "16",
            "-threads",
            "1",
            "-f",
            "rawvideo",
        ],
    )
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, 64, 64) / 255
    if len(frames) != 16:
        raise ValueError("Video model needs a four-second excerpt")
    residual = frames - gaussian_filter(frames, (0, 1, 1))
    return [
        frames.mean(),
        frames.std(),
        np.abs(np.diff(frames, axis=0)).mean(),
        residual.std(),
        np.abs(np.diff(residual, axis=0)).mean(),
    ]


def writing_features(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    words, lengths = [], []
    for sentence in parts:
        tokens = re.findall(r"[a-z]+", sentence.lower())[: 45 - len(words)]
        if tokens:
            words.extend(tokens)
            lengths.append(len(tokens))
        if len(words) == 45:
            break
    if len(words) < 45 or len(lengths) < 2:
        raise ValueError("Text model needs at least 45 English words spanning two sentences")
    word_lengths = list(map(len, words))
    bigrams = Counter(zip(words, words[1:], strict=False))
    return [
        np.mean(word_lengths),
        np.std(word_lengths),
        np.std(lengths) / np.mean(lengths),
        1 - len(bigrams) / (len(words) - 1),
    ]


EXTRACTORS = dict(
    images=image_features, music=music_features, video=video_features, writing=writing_features
)
