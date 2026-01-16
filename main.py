# main.py
import os
# Отключаем спам от TensorFlow
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# Отключаем лишние логи Qt (попытка)
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.svg.warning=false"

import sys
from PyQt5.QtWidgets import QApplication
from gui_main import MainWindow

def main():
    # Важно создать QApplication ДО импорта тем
    app = QApplication(sys.argv)
    
    try:
        from qt_material import apply_stylesheet
        # Используем простую тему, чтобы уменьшить количество SVG ошибок на Windows
        apply_stylesheet(app, theme='dark_medical.xml', invert_secondary=False)
    except ImportError:
        pass
    except Exception as e:
        print(f"Theme warning: {e}")

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
