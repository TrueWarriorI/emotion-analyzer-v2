# analysis_worker.py
import os
import tempfile
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from audio_utils import AudioProcessor

class AnalysisWorker(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, wav_path: str, noise_level: str, recognizer_instance, parent=None):
        super().__init__(parent)
        self.wav_path = wav_path
        self.noise_level = noise_level
        self.audio_processor = AudioProcessor()
        self.emotion_recognizer = recognizer_instance

    def run(self):
        try:
            self.progress.emit(5)
            # 1. Загрузка
            y, sr = self.audio_processor.load_audio(self.wav_path)
            
            self.progress.emit(20)
            # 2. Шумоподавление
            y_denoised = self.audio_processor.reduce_noise(y, sr, level=self.noise_level)
            
            # Сохранение временного файла
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                temp_wav_path = tmp.name
            self.audio_processor.save_wav(temp_wav_path, y_denoised, sr)
            
            self.progress.emit(40)
            # 3. Фичи и Питч
            features = self.audio_processor.extract_features(y_denoised, sr)
            pitch_t, pitch_f0 = self.audio_processor.extract_pitch(y_denoised, sr)
            
            self.progress.emit(60)
            # 4. Глобальная эмоция
            emo_result = self.emotion_recognizer.predict(temp_wav_path)
            
            self.progress.emit(80)
            # 5. Timeline (Динамика)
            # Режем на куски по 3 секунды с шагом 1.5 сек (перекрытие)
            chunk_dur = 3
            step = 1.5
            chunk_samples = int(chunk_dur * sr)
            step_samples = int(step * sr)
            
            timeline = [] # [{"time": 1.5, "happy": 0.1, "angry": 0.9...}]
            
            for start in range(0, len(y_denoised) - chunk_samples + 1, step_samples):
                chunk = y_denoised[start : start + chunk_samples]
                # Быстрый прогон куска
                probs = self.emotion_recognizer.predict_audio_segment(chunk, sr)
                
                # Записываем точку времени (середина куска)
                time_point = (start + chunk_samples/2) / sr
                entry = {"time": time_point}
                entry.update(probs)
                timeline.append(entry)
            
            result = {
                "y_raw": y,
                "y_denoised": y_denoised,
                "sr": sr,
                "features": features,
                "pitch_t": pitch_t,
                "pitch_f0": pitch_f0,
                "emotion_ru": emo_result.get("emotion_ru", "Н/Д"),
                "confidence": emo_result.get("confidence", "Н/Д"),
                "top3_ru": emo_result.get("top3_ru", []),
                "timeline": timeline,
                "temp_wav_path": temp_wav_path
            }
            
            self.progress.emit(100)
            self.finished.emit(result)
            
            # Удаляем времянку (или оставляем, если нужна для плеера, но мы играем из памяти)
            if os.path.exists(temp_wav_path):
                try: os.remove(temp_wav_path)
                except: pass

        except Exception as e:
            self.error.emit(str(e))
            import traceback
            traceback.print_exc()
