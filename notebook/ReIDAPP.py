from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QLineEdit, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage
from PIL import Image
import sys
import numpy as np

class ReIDApp(QWidget):
    def __init__(self, results, image_path):
        super().__init__()
        self.setWindowTitle("Ré-identification manuelle")
        self.results = results
        self.image = Image.open(image_path)
        self.index = 0
        self.updated_results = []

        # Widgets
        self.image_label = QLabel()
        self.id_input = QLineEdit()
        self.id_input.setPlaceholderText("Entrez l'ID de la personne")
        self.next_button = QPushButton("Suivant")

        self.next_button.clicked.connect(self.next_person)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(self.id_input)
        layout.addWidget(self.next_button)
        self.setLayout(layout)

        self.show_person()

    def show_person(self):
        if self.index >= len(self.results):
            self.finish()
            return

        person = self.results[self.index]
        box = person["boxes_xyxy"]
        cropped = self.image.crop(box)

        img_np = np.array(cropped.convert("RGB"))
        h, w, ch = img_np.shape
        bytes_per_line = ch * w
        qimg = QImage(img_np.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(256, 256)
        self.image_label.setPixmap(pixmap)
        self.id_input.setText("")

    def next_person(self):
        person_id = self.id_input.text().strip()
        if person_id != "":
            self.results[self.index]["person_id"] = person_id
            self.updated_results.append(self.results[self.index])

        self.index += 1
        self.show_person()

    def finish(self):
        QMessageBox.information(self, "Terminé", "Ré-identification terminée.")
        self.close()

def manual_reid_gui(results, image_path):
    app = QApplication.instance() or QApplication(sys.argv)
    window = ReIDApp(results, image_path)
    window.show()
    app.exec()
    return window.updated_results