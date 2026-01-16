# gui_main.py
import os
import sys
import numpy as np
import librosa
import sounddevice as sd
from fpdf import FPDF
from datetime import datetime
import tempfile

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QProgressBar, QTableWidget, QTableWidgetItem,
    QMessageBox, QGroupBox, QSplitter
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt

from audio_utils import AudioProcessor
from mic_recorder import MicRecorder
from analysis_worker import AnalysisWorker
from emotion_recognizer import EmotionRecognizer

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        plt.style.use('dark_background')
        self.figure = plt.figure(figsize=(width, height), dpi=dpi)
        self.figure.patch.set_facecolor('none')
        
        self.ax_wave = self.figure.add_subplot(311)
        self.ax_spec = self.figure.add_subplot(312)
        self.ax_emo = self.figure.add_subplot(313)
        
        super(MplCanvas, self).__init__(self.figure)
        self.figure.tight_layout()

class ModelLoaderThread(QThread):
    finished = pyqtSignal(object)
    def run(self):
        try:
            recognizer = EmotionRecognizer(model_name="multilingual")
            self.finished.emit(recognizer)
        except Exception:
            self.finished.emit(None)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Voice Analysis Pro 2026: Lab Edition")
        self.resize(1300, 900)

        self.current_wav_path = None
        self.current_y_raw = None
        self.current_y_denoised = None
        self.current_sr = None
        self.last_result = None
        
        self.recorder = None
        self.emotion_model = None 

        self.audio_processor = AudioProcessor()

        # --- UI Setup ---
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Left Control Panel
        left_panel = QWidget()
        left_panel.setFixedWidth(340)
        left_layout = QVBoxLayout(left_panel)
        
        # 1. Запись
        gb_rec = QGroupBox("Запись микрофона")
        l_rec = QVBoxLayout()
        self.btn_record = QPushButton("Начать запись")
        self.btn_record.clicked.connect(self.toggle_recording)
        self.btn_record.setProperty('class', 'success')
        self.vu_meter = QProgressBar()
        self.vu_meter.setRange(0, 100)
        self.vu_meter.setFixedHeight(8)
        self.vu_meter.setTextVisible(False)
        l_rec.addWidget(self.btn_record)
        l_rec.addWidget(self.vu_meter)
        gb_rec.setLayout(l_rec)

        # 2. Файл и Плеер
        gb_file = QGroupBox("Аудио контроль")
        l_file = QVBoxLayout()
        self.btn_load = QPushButton("Загрузить файл")
        self.btn_load.clicked.connect(self.load_wav_dialog)
        self.lbl_file = QLabel("Файл не выбран")
        self.lbl_file.setStyleSheet("color: #80CBC4; font-size: 10px;")
        
        # Плеер
        h_player = QHBoxLayout()
        self.btn_play_orig = QPushButton("▶ Original")
        self.btn_play_orig.clicked.connect(lambda: self.play_audio("raw"))
        self.btn_play_clean = QPushButton("▶ Clean")
        self.btn_play_clean.clicked.connect(lambda: self.play_audio("clean"))
        self.btn_play_clean.setEnabled(False)
        self.btn_stop = QPushButton("⬛ Stop")
        self.btn_stop.clicked.connect(self.stop_audio)
        self.btn_stop.setProperty('class', 'danger')
        
        h_player.addWidget(self.btn_play_orig)
        h_player.addWidget(self.btn_play_clean)
        l_file.addWidget(self.btn_load)
        l_file.addWidget(self.lbl_file)
        l_file.addLayout(h_player)
        l_file.addWidget(self.btn_stop)
        gb_file.setLayout(l_file)

        # 3. Анализ
        gb_ana = QGroupBox("Анализ")
        l_ana = QVBoxLayout()
        l_ana.addWidget(QLabel("Шумоподавление:"))
        self.combo_noise = QComboBox()
        self.combo_noise.addItems(["Low", "Medium", "High"])
        self.combo_noise.setCurrentText("Medium")
        
        self.btn_analyze = QPushButton("Запустить анализ")
        self.btn_analyze.clicked.connect(self.run_analysis)
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.setProperty('class', 'warning')
        
        self.pbar = QProgressBar()
        self.lbl_status = QLabel("Загрузка движка...")
        self.lbl_status.setStyleSheet("color: orange")

        l_ana.addWidget(self.combo_noise)
        l_ana.addWidget(self.btn_analyze)
        l_ana.addWidget(self.pbar)
        l_ana.addWidget(self.lbl_status)
        gb_ana.setLayout(l_ana)

        # 4. Результаты (Таблица)
        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Метрика", "Значение"])
        self.table.horizontalHeader().setStretchLastSection(True)
        
        # 5. Кнопки экспорта (ВЕРНУЛИ!)
        h_export = QHBoxLayout()
        
        self.btn_save_denoised = QPushButton("💾 Сохранить WAV")
        self.btn_save_denoised.clicked.connect(self.save_denoised)
        self.btn_save_denoised.setEnabled(False)
        self.btn_save_denoised.setStyleSheet("background-color: #009688; color: white;")
        
        self.btn_pdf = QPushButton("📄 PDF Отчет")
        self.btn_pdf.clicked.connect(self.export_pdf)
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.setStyleSheet("background-color: #3F51B5; color: white;")
        
        h_export.addWidget(self.btn_save_denoised)
        h_export.addWidget(self.btn_pdf)

        left_layout.addWidget(gb_rec)
        left_layout.addWidget(gb_file)
        left_layout.addWidget(gb_ana)
        left_layout.addWidget(self.table)
        left_layout.addLayout(h_export)

        # Right Graph Panel
        self.canvas = MplCanvas(self, width=8, height=6, dpi=100)
        
        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter)

        # Init Model
        self.loader = ModelLoaderThread()
        self.loader.finished.connect(self.on_model_loaded)
        self.loader.start()

    def on_model_loaded(self, model):
        if model:
            self.emotion_model = model
            self.lbl_status.setText("Система готова")
            self.lbl_status.setStyleSheet("color: #69F0AE")
            if self.current_wav_path: 
                self.btn_analyze.setEnabled(True)
        else:
            self.lbl_status.setText("Ошибка ML!")

    def toggle_recording(self):
        if self.recorder is None:
            self.btn_record.setText("Остановить")
            self.btn_record.setProperty('class', 'danger')
            self.refresh_style(self.btn_record)
            self.recorder = MicRecorder(out_path="mic_record.wav")
            self.recorder.amplitude_changed.connect(self.vu_meter.setValue)
            self.recorder.recording_finished.connect(self.on_record_finished)
            self.recorder.start()
        else:
            self.recorder.stop_recording()
            self.btn_record.setText("Начать запись")
            self.btn_record.setProperty('class', 'success')
            self.refresh_style(self.btn_record)
            self.recorder = None
            self.vu_meter.setValue(0)

    def refresh_style(self, w):
        w.style().unpolish(w)
        w.style().polish(w)

    def on_record_finished(self, path):
        self.load_wav(path)

    def load_wav_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Открыть WAV", "", "WAV (*.wav)")
        if p: 
            self.load_wav(p)

    def load_wav(self, path):
        self.current_wav_path = path
        self.lbl_file.setText(os.path.basename(path))
        try:
            y, sr = librosa.load(path, sr=16000, mono=True)
            self.current_y_raw = y
            self.current_sr = sr
            
            # Предпросмотр
            self.canvas.ax_wave.clear()
            self.canvas.ax_wave.plot(y, color='#4DD0E1', linewidth=0.5)
            self.canvas.ax_wave.set_title("Исходный сигнал")
            self.canvas.ax_wave.axis('off')
            self.canvas.draw()
            
            if self.emotion_model: 
                self.btn_analyze.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", str(e))

    def play_audio(self, kind):
        self.stop_audio()
        if kind == "raw" and self.current_y_raw is not None:
            sd.play(self.current_y_raw, self.current_sr)
        elif kind == "clean" and self.current_y_denoised is not None:
            sd.play(self.current_y_denoised, self.current_sr)

    def stop_audio(self):
        sd.stop()

    def run_analysis(self):
        if not self.current_wav_path: 
            return
        self.btn_analyze.setEnabled(False)
        self.pbar.setValue(0)
        self.lbl_status.setText("Обработка...")
        
        self.worker = AnalysisWorker(
            self.current_wav_path, 
            self.combo_noise.currentText(), 
            self.emotion_model
        )
        self.worker.progress.connect(self.pbar.setValue)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

    def on_worker_error(self, e):
        self.btn_analyze.setEnabled(True)
        QMessageBox.critical(self, "Ошибка анализа", str(e))

    def on_finished(self, res):
        self.btn_analyze.setEnabled(True)
        self.lbl_status.setText("Готово")
        self.btn_play_clean.setEnabled(True)
        self.btn_pdf.setEnabled(True)
        self.btn_save_denoised.setEnabled(True)
        
        self.current_y_denoised = res["y_denoised"]
        self.last_result = res
        
        self.plot_results(res)
        self.fill_table(res)

    def plot_results(self, res):
        self.canvas.ax_wave.clear()
        self.canvas.ax_spec.clear()
        self.canvas.ax_emo.clear()
        
        y = res["y_denoised"]
        sr = res["sr"]
        t = np.linspace(0, len(y)/sr, len(y))
        
        # 1. Wave
        self.canvas.ax_wave.plot(t, y, color='#00BCD4', linewidth=0.5)
        self.canvas.ax_wave.set_title("Сигнал (Denoised)", color='white', fontsize=10)
        self.canvas.ax_wave.set_facecolor('none')
        
        # 2. Spec + Pitch
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        self.canvas.ax_spec.imshow(D, aspect='auto', origin='lower', cmap='magma', 
                                   extent=[t[0], t[-1], 0, sr/2])
        
        # Рисуем Pitch (зеленым)
        pitch_t = res["pitch_t"]
        pitch_f0 = res["pitch_f0"]
        self.canvas.ax_spec.plot(pitch_t, pitch_f0, color='#00E676', linewidth=1.5, label="F0 (Pitch)")
        self.canvas.ax_spec.legend(loc='upper right', fontsize='small')
        self.canvas.ax_spec.set_title("Спектрограмма + Основной тон", color='white', fontsize=10)
        self.canvas.ax_spec.set_ylim(0, 4000)
        
        # 3. Timeline
        timeline = res["timeline"]
        if timeline:
            times = [x["time"] for x in timeline]
            labels = ["Злость", "Грусть", "Счастье", "Нейтральность"]
            colors = {"Злость": "red", "Грусть": "blue", "Счастье": "yellow", "Нейтральность": "grey"}
            
            for lbl in labels:
                vals = [x.get(lbl, 0) for x in timeline]
                self.canvas.ax_emo.plot(times, vals, label=lbl, color=colors.get(lbl, 'white'), 
                                       marker='o', markersize=3)
                
            self.canvas.ax_emo.set_title("Динамика эмоций во времени", color='white', fontsize=10)
            self.canvas.ax_emo.legend(loc='upper right', fontsize='x-small')
            self.canvas.ax_emo.set_ylim(0, 1.1)
        
        self.canvas.figure.tight_layout()
        self.canvas.draw()

    def fill_table(self, res):
        rows = [
            ("Эмоция", res["emotion_ru"]),
            ("Уверенность", res["confidence"]),
            ("RMS (Энергия)", f"{res['features']['rms_mean']:.3f}"),
            ("ZCR (Шумность)", f"{res['features']['zcr_mean']:.3f}"),
            ("Тон (Mean F0)", f"{np.nanmean(res['pitch_f0']):.1f} Hz")
        ]
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(k))
            self.table.setItem(i, 1, QTableWidgetItem(v))

    def save_denoised(self):
        """Сохраняет очищенный WAV файл."""
        if self.current_y_denoised is None:
            QMessageBox.warning(self, "Ошибка", "Нет обработанного сигнала для сохранения")
            return
            
        fname, _ = QFileDialog.getSaveFileName(
            self, 
            "Сохранить обработанный WAV", 
            "denoised.wav", 
            "WAV Files (*.wav)"
        )
        if not fname: 
            return
        
        try:
            self.audio_processor.save_wav(fname, self.current_y_denoised, self.current_sr)
            QMessageBox.information(self, "Успех", f"Файл сохранен:\n{fname}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка сохранения", str(e))

    def export_pdf(self):
        """Экспортирует отчет в PDF."""
        if not self.last_result:
            QMessageBox.warning(self, "Ошибка", "Нет результатов анализа для экспорта")
            return
        
        fname, _ = QFileDialog.getSaveFileName(
            self, 
            "Сохранить PDF отчет", 
            "voice_analysis_report.pdf", 
            "PDF (*.pdf)"
        )
        if not fname: 
            return
        
        try:
            # Создаем временный файл для изображения графика
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                temp_img = tmp.name
            
            # Сохраняем график
            self.canvas.figure.savefig(temp_img, facecolor='#1a1a1a', dpi=100)
            
            # Создаем PDF
            pdf = FPDF(orientation='P', unit='mm', format='A4')
            pdf.add_page()
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 10, "Voice Analysis Report", ln=True, align='C')
            
            pdf.set_font("Arial", '', 10)
            pdf.cell(0, 8, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
            pdf.ln(5)
            
            # Основные результаты
            pdf.set_font("Arial", 'B', 11)
            pdf.cell(0, 8, "Analysis Results:", ln=True)
            
            pdf.set_font("Arial", '', 10)
            res = self.last_result
            
            pdf.cell(0, 6, f"File: {os.path.basename(self.current_wav_path)}", ln=True)
            pdf.cell(0, 6, f"Detected Emotion: {res['emotion_ru']}", ln=True)
            pdf.cell(0, 6, f"Confidence: {res['confidence']}", ln=True)
            pdf.cell(0, 6, f"Noise Reduction Level: {self.combo_noise.currentText()}", ln=True)
            pdf.ln(5)
            
            # Характеристики
            pdf.set_font("Arial", 'B', 11)
            pdf.cell(0, 8, "Signal Characteristics:", ln=True)
            
            pdf.set_font("Arial", '', 10)
            pdf.cell(0, 6, f"RMS Energy: {res['features']['rms_mean']:.4f}", ln=True)
            pdf.cell(0, 6, f"Zero Crossing Rate: {res['features']['zcr_mean']:.4f}", ln=True)
            pdf.cell(0, 6, f"Mean Pitch (F0): {np.nanmean(res['pitch_f0']):.1f} Hz", ln=True)
            pdf.ln(5)
            
            # График (если существует)
            if os.path.exists(temp_img):
                pdf.set_font("Arial", 'B', 11)
                pdf.cell(0, 8, "Analysis Graphs:", ln=True)
                pdf.ln(2)
                
                # Вставляем изображение (ширина 190мм, как в A4)
                pdf.image(temp_img, x=10, y=pdf.get_y(), w=190)
            
            # Сохраняем PDF
            pdf.output(fname)
            
            # Удаляем временное изображение
            if os.path.exists(temp_img):
                try:
                    os.remove(temp_img)
                except:
                    pass
            
            QMessageBox.information(self, "Успех", f"Отчет сохранен:\n{fname}")
            
        except Exception as e:
            QMessageBox.critical(self, "Ошибка PDF", f"Ошибка при создании отчета:\n{str(e)}")