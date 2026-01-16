# audio_utils.py
import numpy as np
import librosa
import soundfile as sf
from voice_denoiser import VoiceDenoiser

class AudioProcessor:
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr

    def load_audio(self, path):
        # Загружаем с нативной частотой, потом ресемплим если надо
        y, sr = librosa.load(path, sr=self.target_sr, mono=True)
        y = self.normalize_audio(y)
        return y, sr

    def normalize_audio(self, y):
        if len(y) == 0:
            return y
        max_val = np.max(np.abs(y))
        if max_val > 0:
            y = y / max_val
        return y

    def reduce_noise(self, y, sr, level="Medium"):
        if len(y) == 0:
            return y
        
        denoiser = VoiceDenoiser(sample_rate=sr)
        
        if level == "Low":
            clean = denoiser.denoise(y, method="wiener", noise_duration=0.5, alpha=0.95, noise_floor=0.02)
        elif level == "High":
            clean = denoiser.denoise(y, method="hybrid", noise_duration=0.5, spectral_alpha=2.0, wiener_alpha=0.98)
        else: # Medium
            clean = denoiser.denoise(y, method="hybrid", noise_duration=0.5, spectral_alpha=1.8, wiener_alpha=0.98)
            
        return self.normalize_audio(clean)

    def save_wav(self, path, y, sr):
        sf.write(path, y, sr)

    def extract_features(self, y, sr):
        # Базовые фичи
        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        
        features = {
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "centroid_mean": float(np.mean(centroid)),
        }
        return features

    def extract_pitch(self, y, sr):
        """
        Извлекает основной тон (F0) с помощью алгоритма pYIN.
        Возвращает: times (время), f0 (частота)
        """
        # pYIN - вероятностный алгоритм, лучший для голоса
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('C2'), 
            fmax=librosa.note_to_hz('C6'),
            sr=sr,
            frame_length=2048,
            hop_length=512
        )
        times = librosa.times_like(f0, sr=sr, hop_length=512)
        return times, f0
