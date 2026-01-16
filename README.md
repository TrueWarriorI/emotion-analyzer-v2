# emotion-analyzer-v2

# Voice Analysis Pro — Speech Processing & Emotion Recognition (Desktop)

## Overview
Voice Analysis Pro is a desktop application for analyzing speech recordings.
The system performs noise reduction, extracts acoustic features, estimates pitch (F0), and predicts speech emotion using a Transformer-based model.
The application provides a graphical interface for visualization and supports exporting an analysis report to PDF.

## Main Capabilities
- Audio input:
  - Load WAV files from disk
  - Record from microphone (non-blocking)
- Signal processing:
  - Noise reduction (spectral / Wiener / hybrid pipeline)
  - Normalization and resampling to 16 kHz (internal processing rate)
- Feature extraction:
  - MFCC statistics (mean/std)
  - RMS energy, Zero-Crossing Rate (ZCR), spectral centroid
  - Fundamental frequency (F0 / pitch) tracking (pYIN)
- Emotion recognition:
  - Emotion prediction from speech using a Wav2Vec2-based sequence classification model (HuggingFace Transformers)
  - Probability distribution and top-k output
  - Timeline analysis by processing overlapping segments (emotion dynamics)
- UI & export:
  - Waveform and spectrogram visualization
  - Pitch contour overlay
  - Emotion timeline plot
  - Audio playback (original vs denoised)
  - PDF report export

## Project Structure
```text
.
├── main.py                  # Application entry point (QApplication, theming)
├── gui_main.py              # Main window: UI, plots, playback, export
├── analysis_worker.py        # Background analysis pipeline (QThread)
├── mic_recorder.py           # Microphone recording thread (sounddevice)
├── audio_utils.py            # Audio I/O, normalization, denoise wrapper, features, pitch
├── voice_denoiser.py         # STFT-based denoising (spectral / Wiener / hybrid)
└── emotion_recognizer.py     # Emotion model wrapper (Transformers Wav2Vec2)

# Voice Analysis Pro — обработка речи и распознавание эмоций (Desktop)

## Описание
Voice Analysis Pro — настольное приложение для анализа голосовых записей.
Система выполняет шумоподавление, извлекает акустические признаки, оценивает основной тон (F0) и распознаёт эмоцию по речи с использованием Transformer-модели.
Интерфейс предназначен для визуализации сигнала/спектрограммы и формирования PDF-отчёта.

## Основной функционал
- Источник аудио:
  - Загрузка WAV файлов
  - Запись с микрофона (без блокировки интерфейса)
- Обработка сигнала:
  - Шумоподавление (spectral / Wiener / hybrid)
  - Нормализация и приведение к 16 kHz для анализа
- Извлечение признаков:
  - Статистики MFCC (mean/std)
  - RMS, ZCR, спектральный центроид
  - Основной тон (F0 / pitch) методом pYIN
- Распознавание эмоций:
  - Предсказание эмоции по речи на базе Wav2Vec2 (HuggingFace Transformers)
  - Вероятности по классам и топ-k
  - Динамика эмоций во времени (анализ перекрывающихся сегментов)
- UI и экспорт:
  - Визуализация: сигнал, спектрограмма, наложение F0
  - График динамики эмоций (timeline)
  - Проигрывание: оригинал / очищенный сигнал
  - Экспорт PDF отчёта

## Структура проекта
```text
.
├── main.py                  # Точка входа (QApplication, тема интерфейса)
├── gui_main.py              # Главное окно: UI, графики, плеер, экспорт
├── analysis_worker.py        # Фоновый поток анализа (QThread)
├── mic_recorder.py           # Запись с микрофона (sounddevice) в отдельном потоке
├── audio_utils.py            # I/O, нормализация, обёртка денойзера, признаки, pitch
├── voice_denoiser.py         # Шумоподавление на STFT (spectral / Wiener / hybrid)
└── emotion_recognizer.py     # Обёртка модели эмоций (Transformers Wav2Vec2)
