# emotion_recognizer.py
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
import warnings

# Блокируем лишние предупреждения
warnings.filterwarnings('ignore')

EMO_MAP_RU = {
    "happy": "Счастье", "sad": "Грусть", "angry": "Злость", "fear": "Страх",
    "surprise": "Удивление", "disgust": "Отвращение", "neutral": "Нейтральность",
}

class EmotionRecognizer:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(EmotionRecognizer, cls).__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self, model_name: str = "auto"):
        if self.initialized: return
        
        print("Инициализация модели ML...")
        self.model_name = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
        self.model_labels = ['angry', 'calm', 'disgust', 'fearful', 'happy', 'neutral', 'sad', 'surprised']
        
        try:
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_name)
            self.model.eval()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            self.initialized = True
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def _normalize_probs(self, probs):
        probs_en_raw = {self.model_labels[i]: float(probs[i]) for i in range(len(self.model_labels))}
        
        label_map = {
            'angry': 'angry', 'calm': 'neutral', 'disgust': 'disgust',
            'fearful': 'fear', 'fear': 'fear', 'happy': 'happy',
            'neutral': 'neutral', 'sad': 'sad', 'surprised': 'surprise',
            'surprise': 'surprise'
        }
        
        probs_norm = {}
        for label, prob in probs_en_raw.items():
            norm_label = label_map.get(label.lower(), label.lower())
            probs_norm[norm_label] = probs_norm.get(norm_label, 0.0) + prob
            
        sorted_probs = dict(sorted(probs_norm.items(), key=lambda x: x[1], reverse=True))
        probs_ru = {EMO_MAP_RU.get(k, k): v for k, v in sorted_probs.items()}
        return probs_ru

    def predict_audio_segment(self, audio_array, sr=16000):
        if len(audio_array) < 1000: return {}
        
        # --- FIX: Добавлен max_length для предотвращения ValueError ---
        # 30 секунд * 16000 Гц = 480000 сэмплов
        max_len_samples = 16000 * 30 
        
        inputs = self.feature_extractor(
            audio_array, 
            sampling_rate=sr, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=max_len_samples 
        )
        inputs = {key: val.to(self.device) for key, val in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.nn.functional.softmax(logits, dim=-1)[0].cpu().numpy()
            
        return self._normalize_probs(probs)

    def predict(self, wav_path: str):
        speech, sr = librosa.load(wav_path, sr=16000, mono=True)
        if len(speech) > 30 * sr: speech = speech[:30 * sr]
        
        probs_ru = self.predict_audio_segment(speech, sr)
        
        if not probs_ru: return {"emotion_ru": "Error"}
        
        top_emo = next(iter(probs_ru.keys()))
        max_prob = list(probs_ru.values())[0]
        
        confidence = "Высокая" if max_prob > 0.7 else "Средняя" if max_prob > 0.4 else "Низкая"
        
        return {
            "emotion_ru": top_emo,
            "probs_ru": probs_ru,
            "top3_ru": list(probs_ru.items())[:3],
            "confidence": confidence,
            "max_prob": max_prob
        }
