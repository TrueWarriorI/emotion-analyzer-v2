# mic_recorder.py
import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt5.QtCore import QThread, pyqtSignal

class MicRecorder(QThread):
    recording_finished = pyqtSignal(str)
    error = pyqtSignal(str)
    amplitude_changed = pyqtSignal(int)  # Сигнал уровня громкости (0-100)

    def __init__(self, sr: int = 16000, out_path: str = "mic_record.wav", parent=None):
        super().__init__(parent)
        self.sr = sr
        self.out_path = out_path
        self._data_chunks = []
        self._is_running = False
        self._is_paused = False

    def callback(self, indata, frames, time, status):
        if not self._is_running or self._is_paused:
            return
            
        self._data_chunks.append(indata.copy())
        
        # Вычисляем громкость для UI (RMS)
        rms = np.sqrt(np.mean(indata**2))
        # Эвристическое преобразование в 0-100 для прогрессбара
        # Обычно речь лежит в диапазоне 0.01 - 0.5
        level = int(np.clip(rms * 400, 0, 100))
        self.amplitude_changed.emit(level)

    def run(self):
        try:
            self._data_chunks = []
            self._is_running = True
            
            with sd.InputStream(samplerate=self.sr, channels=1, callback=self.callback):
                while self._is_running:
                    sd.sleep(50) # Проверка флага каждые 50мс
            
            if self._data_chunks:
                data = np.concatenate(self._data_chunks, axis=0)
                sf.write(self.out_path, data, self.sr)
                self.recording_finished.emit(self.out_path)
                
        except Exception as e:
            self.error.emit(str(e))

    def stop_recording(self):
        self._is_running = False
