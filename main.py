import sys
import os
import time
from pathlib import Path
import cv2 as cv

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPainterPath, QRegion
from PySide6.QtMultimedia import QMediaDevices
from app import MemeDetector, without_distortions
from ui_setup import setup_ui





def main():
    if getattr(sys, 'frozen', False):
        bundle_dir = Path(sys._MEIPASS)
        app_dir = Path(sys.executable).resolve().parent
    else:
        bundle_dir = Path(__file__).resolve().parent
        app_dir = bundle_dir

    base_dir = Path(__file__).resolve().parent
    screenshots_dir = base_dir / "screenshots"
    screenshots_dir.mkdir(exist_ok=True)

    app = QApplication(sys.argv)
    window = setup_ui(base_dir)
    detector = MemeDetector(base_dir)

    # Находим элементы интерфейса
    video_lbl = window.findChild(object, "video_label")
    lbl_mood = window.findChild(object, "lbl_mood")
    lbl_cam_status = window.findChild(object, "lbl_cam_status")
    btn_calibrate = window.findChild(object, "btn_calibrate")
    btn_mirror = window.findChild(object, "btn_mirror")
    btn_debug = window.findChild(object, "btn_debug")
    btn_memes_dir = window.findChild(object, "btn_memes_dir")
    btn_snapshot = window.findChild(object, "btn_snapshot")
    btn_pause = window.findChild(object, "btn_pause")
    btn_screenshots = window.findChild(object, "btn_screenshots")
    combo_cam = window.findChild(object, "combo_cam")

    if video_lbl:
        path = QPainterPath()
        path.addRoundedRect(0, 0, video_lbl.width(), video_lbl.height(), 16, 16)
        video_lbl.setMask(QRegion(path.toFillPolygon().toPolygon()))
    # Состояние камеры и режимов
    state = {
        "cap": cv.VideoCapture(0, cv.CAP_MSMF),
        "is_paused": False,
        "is_mirror": True,
        "show_debug": True,
        "last_frame": None,
    }
    state["cap"].set(cv.CAP_PROP_BUFFERSIZE, 1)
    # Привязываем кнопки
    if btn_calibrate:
        def on_calibrate():
            if detector.save_neutral():
                btn_calibrate.setText("Лицо запомнено!")
                QTimer.singleShot(1500, lambda: btn_calibrate.setText("Запомнить лицо"))
        btn_calibrate.clicked.connect(on_calibrate)

    if btn_mirror:
        def on_mirror():
            state["is_mirror"] = not state["is_mirror"]
            btn_mirror.setText(f"Отзеркалить: {'ВКЛ' if state['is_mirror'] else 'ВЫКЛ'}")
        btn_mirror.clicked.connect(on_mirror)

    if btn_debug:
        def on_debug():
            state["show_debug"] = not state["show_debug"]
            btn_debug.setText(f"Текст эмоции: {'ВКЛ' if state['show_debug'] else 'ВЫКЛ'}")
        btn_debug.clicked.connect(on_debug)

    if btn_memes_dir:
        btn_memes_dir.clicked.connect(lambda: os.startfile(base_dir / "memes"))

    if btn_screenshots:
        btn_screenshots.clicked.connect(lambda: os.startfile(screenshots_dir))

    if btn_pause:
        def on_pause():
            state["is_paused"] = not state["is_paused"]
            if lbl_cam_status:
                lbl_cam_status.setText("Camera Paused" if state["is_paused"] else "Webcam Ready!")
        btn_pause.clicked.connect(on_pause)

    if btn_snapshot:
        def on_snapshot():
            if state["last_frame"] is not None:
                fname = screenshots_dir / f"wojak_{int(time.time())}.png"
                cv.imwrite(str(fname), state["last_frame"])
                if lbl_cam_status:
                    lbl_cam_status.setText("Скрин сохранён!")
                    QTimer.singleShot(1500, lambda: lbl_cam_status.setText("Webcam Ready!"))
        btn_snapshot.clicked.connect(on_snapshot)

    available_cameras = QMediaDevices.videoInputs()
    
    if combo_cam:
        combo_cam.blockSignals(True) # Временно отключаем сигнал, пока заполняем список
        combo_cam.clear()
        if not available_cameras:
            combo_cam.addItem("Камеры не найдены", -1)
        else:
            for idx, cam_info in enumerate(available_cameras):
                # cam_info.description() вернёт реальное имя ("e2eSoft iVCam", "HD Webcam" и т.д.)
                # А вторым аргументом (userData) сохраняем точный индекс idx для OpenCV!
                combo_cam.addItem(cam_info.description(), idx)
        combo_cam.blockSignals(False)
    QApplication.processEvents()
    # Открываем первую найденную камеру (или -1, если их нет)
    initial_cam_idx = 0 if available_cameras else -1
    state = {
        "cap": cv.VideoCapture(initial_cam_idx, cv.CAP_MSMF) if initial_cam_idx >= 0 else None,
        "is_paused": False,
        "is_mirror": True,
        "show_debug": True,
        "last_frame": None,
    }
    if state["cap"] and state["cap"].isOpened():
        state["cap"].set(cv.CAP_PROP_BUFFERSIZE, 1)
    elif lbl_cam_status:
        lbl_cam_status.setText("Камера не найдена")

    if combo_cam:
        def on_cam_change(combo_index):
            cam_idx = combo_cam.itemData(combo_index)
            if state["cap"]:
                state["cap"].release()
            if cam_idx is None or cam_idx < 0:
                return
            state["cap"] = cv.VideoCapture(cam_idx, cv.CAP_DSHOW)
            if state["cap"].isOpened():
                state["cap"].set(cv.CAP_PROP_BUFFERSIZE, 1)
                if lbl_cam_status:
                    lbl_cam_status.setText("Webcam Ready!")
            else:
                if lbl_cam_status:
                    lbl_cam_status.setText("Камера занята или не найдена")

        combo_cam.currentIndexChanged.connect(on_cam_change)

    # Таймер обновления кадров с веб-камеры
    def update_frame():
        if state["is_paused"] or not state["cap"] or not state["cap"].isOpened():
            return

        ret, frame = state["cap"].read()
        if not ret:
            if lbl_cam_status:
                lbl_cam_status.setText("Нет сигнала камеры")
            return

        processed_frame, current_mood = detector.process_frame(
            frame,
            is_mirror=state["is_mirror"],
            show_debug=state["show_debug"]
        )
        state["last_frame"] = processed_frame.copy()

        if lbl_mood:
            lbl_mood.setText(current_mood.upper())

        if video_lbl:
            # Подгоняем кадр с сохранением пропорций (лицо больше не вытянется)
            fitted_frame = without_distortions(processed_frame, video_lbl.width(), video_lbl.height())
            rgb_img = cv.cvtColor(fitted_frame, cv.COLOR_BGR2RGB)
            h_f, w_f, ch = rgb_img.shape
            q_img = QImage(rgb_img.data, w_f, h_f, ch * w_f, QImage.Format_RGB888)
            video_lbl.setPixmap(QPixmap.fromImage(q_img))

    timer = QTimer()
    timer.timeout.connect(update_frame)
    timer.start(30)

    def cleanup():
        timer.stop()
        if state["cap"]:
            state["cap"].release()

    app.aboutToQuit.connect(cleanup)

    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()