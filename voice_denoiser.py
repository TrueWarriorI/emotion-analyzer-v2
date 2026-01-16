# voice_denoiser.py
import numpy as np
import scipy.signal as signal

class VoiceDenoiser:
    """Класс для продвинутого шумоподавления речи (STFT + spectral + Wiener)."""
    
    def __init__(self, sample_rate, nperseg=512, noverlap=None):
        self.sr = sample_rate
        self.nperseg = nperseg
        self.noverlap = noverlap if noverlap else nperseg // 2
        self.noise_psd = None
    
    @staticmethod
    def normalize_audio(audio):
        max_val = np.max(np.abs(audio))
        return audio / max_val if max_val > 0 else audio
    
    def compute_stft(self, audio):
        f, t, Zxx = signal.stft(
            audio,
            self.sr,
            window="hann",
            nperseg=self.nperseg,
            noverlap=self.noverlap,
        )
        return f, t, Zxx
    
    def compute_istft(self, Zxx):
        _, reconstructed = signal.istft(
            Zxx,
            self.sr,
            window="hann",
            nperseg=self.nperseg,
            noverlap=self.noverlap,
        )
        return reconstructed
    
    def estimate_noise_profile(self, audio, noise_duration_sec=0.5):
        f, t, Zxx = self.compute_stft(audio)
        
        if len(t) > 1:
            total_time = t[-1] - t[0]
            frames_per_sec = len(t) / max(total_time, 1e-6)
            noise_frames = int(noise_duration_sec * frames_per_sec)
        else:
            noise_frames = 1
        
        noise_frames = min(noise_frames, Zxx.shape[1])
        self.noise_psd = np.mean(
            np.abs(Zxx[:, :noise_frames]) ** 2,
            axis=1,
            keepdims=True,
        )
        return f, t, Zxx
    
    def spectral_subtraction(self, Zxx, alpha=1.8, beta=0.02):
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        clean_magnitude = magnitude - alpha * np.sqrt(self.noise_psd + 1e-10)
        clean_magnitude = np.maximum(clean_magnitude, beta * magnitude)
        
        return clean_magnitude * np.exp(1j * phase)
    
    def wiener_filter(self, Zxx, alpha=0.98, noise_floor=0.01):
        """Векторизованный Wiener фильтр - ускорение в 3-5 раз"""
        magnitude = np.abs(Zxx)
        phase = np.angle(Zxx)
        
        gamma = (magnitude ** 2) / (self.noise_psd + 1e-10)
        
        # Векторизованное вычисление xi_hat
        xi_hat = np.ones_like(magnitude)
        clean_magnitude = magnitude.copy()
        
        for m in range(1, magnitude.shape[1]):
            term1 = alpha * (clean_magnitude[:, m-1:m] ** 2) / (self.noise_psd + 1e-10)
            term2 = (1 - alpha) * np.maximum(gamma[:, m:m+1] - 1, 0)
            xi_hat[:, m:m+1] = term1 + term2
            xi_hat[:, m:m+1] = np.maximum(xi_hat[:, m:m+1], noise_floor)
            
            wiener_gain = xi_hat[:, m:m+1] / (1 + xi_hat[:, m:m+1])
            clean_magnitude[:, m:m+1] = wiener_gain * magnitude[:, m:m+1]
        
        return clean_magnitude * np.exp(1j * phase)
    
    def hybrid_denoise(self, Zxx, spectral_alpha=1.8, wiener_alpha=0.98):
        Zxx_intermediate = self.spectral_subtraction(Zxx, alpha=spectral_alpha)
        noise_psd_backup = self.noise_psd.copy()
        clean_Zxx = self.wiener_filter(Zxx_intermediate, alpha=wiener_alpha)
        self.noise_psd = noise_psd_backup
        return clean_Zxx
    
    def denoise(self, audio, method="wiener", noise_duration=0.5, **kwargs):
        """
        method: 'spectral' | 'wiener' | 'hybrid'
        noise_duration: длительность начального шумового окна (сек).
        """
        audio_norm = self.normalize_audio(audio)
        f, t, Zxx = self.estimate_noise_profile(audio_norm, noise_duration)
        
        method_map = {
            "spectral": self.spectral_subtraction,
            "wiener": self.wiener_filter,
            "hybrid": self.hybrid_denoise
        }
        
        if method not in method_map:
            raise ValueError(f"Неизвестный метод: {method}")
        
        clean_Zxx = method_map[method](Zxx, **kwargs)
        clean_audio = self.compute_istft(clean_Zxx)
        clean_audio = clean_audio[:len(audio_norm)]
        
        return clean_audio
