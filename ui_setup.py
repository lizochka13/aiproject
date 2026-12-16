from pathlib import Path
from PySide6.QtWidgets import QWidget, QGraphicsDropShadowEffect
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import Qt, QFile, QPoint, QSize, QObject, QEvent
from PySide6.QtGui import QColor, QPixmap, QIcon


def add_glow(widget, blur=20, alpha=220):
    if widget is None:
        return
    glow = QGraphicsDropShadowEffect(widget)
    glow.setBlurRadius(blur)
    glow.setOffset(0, 0)
    glow.setColor(QColor(170, 238, 255, alpha))
    widget.setGraphicsEffect(glow)


def add_shadow(widget):
    if widget is None:
        return
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(15)
    shadow.setOffset(0, 4)
    shadow.setColor(QColor(10, 50, 100, 140))
    widget.setGraphicsEffect(shadow)


def load_pixel_pixmap(widget, filepath: Path, align_center=False):
    if widget is None or not filepath.exists():
        return
    pix = QPixmap(str(filepath))
    sharp_pix = pix.scaled(widget.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
    widget.setPixmap(sharp_pix)
    if align_center:
        widget.setAlignment(Qt.AlignCenter)


def setup_ui(base_dir: Path):
    ui_path = base_dir / "design.ui"
    if not ui_path.exists():
        raise FileNotFoundError(f"Файл {ui_path} не найден!")

    ui_file = QFile(str(ui_path))
    ui_file.open(QFile.ReadOnly)
    loader = QUiLoader()
    window = loader.load(ui_file)
    ui_file.close()

    if window is None:
        raise RuntimeError(f"Ошибка загрузки design.ui: {loader.errorString()}")

    # Прозрачный фон и отключение стандартной рамки Windows
    window.setWindowFlags(Qt.FramelessWindowHint)
    window.setAttribute(Qt.WA_TranslucentBackground)

    # 1. Свечение вокруг экрана камеры и боковых панелей
    video_lbl = window.findChild(object, "video_label")
    add_glow(video_lbl, blur=25, alpha=240)

    for name in ["left_panel", "right_panel", "bottom_frame", "cloud_card"]:
        add_glow(window.findChild(object, name), blur=10, alpha=160)

    # Тень под круглыми кнопками внизу
    for btn_name in ["btn_snapshot", "btn_pause", "btn_screenshots"]:
        add_shadow(window.findChild(object, btn_name))

    # 2. Загрузка твоих пиксель-арт картинок (QLabel)
    # Выпирающий фотик сверху (ищем по возможным именам или по всем QLabel без текста сверху)
    top_cam_lbl = window.findChild(object, "lbl_top_icon") or window.findChild(object, "label")
    if top_cam_lbl and (base_dir / "Спрайт-0001.png").exists():
        load_pixel_pixmap(top_cam_lbl, base_dir / "Спрайт-0001.png")

    load_pixel_pixmap(window.findChild(object, "lbl_bottom_icon"), base_dir / "bubble.png")
    load_pixel_pixmap(window.findChild(object, "lbl_bottom_cloud"), base_dir / "claude.png", align_center=True)

    # 3. Иконки для всех кнопок (верхних и нижних)
    buttons_icons = {
        "btn_min": ("icon_min.png", 16),
        "btn_max": ("icon_max.png", 16),
        "btn_close": ("icon_close.png", 16),
        "btn_snapshot": ("icon_camera.png", 64),
        "btn_pause": ("icon_pause.png", 64),
        "btn_screenshots": ("icon_gallery.png", 64),
    }
    for btn_name, (icon_file, size_px) in buttons_icons.items():
        btn = window.findChild(object, btn_name)
        icon_path = base_dir / icon_file
        if btn and icon_path.exists():
            btn.setText("")
            btn.setIcon(QIcon(str(icon_path)))
            btn.setIconSize(QSize(size_px, size_px))

    # Стрелочка для выпадающего списка камер
    combo_cam = window.findChild(object, "combo_cam")
    arrow_path = base_dir / "arrow_down.png"
    if combo_cam and arrow_path.exists():
        combo_cam.setStyleSheet(combo_cam.styleSheet() + f"""
            QComboBox::down-arrow {{
                image: url({arrow_path.as_posix()});
                width: 14px;
                height: 8px;
                margin-right: 8px;
            }}
        """)

    # 4. Надёжное перетаскивание окна через фильтр событий (ловит мышь поверх всех рамок)
    class DragFilter(QObject):
        def __init__(self, target_window):
            super().__init__(target_window)
            self.win = target_window
            self.drag_pos = None

        def eventFilter(self, obj, event):
            # Не таскаем окно, если кликнули по кнопкам управления или списку
            if obj.objectName() in ["btn_min", "btn_max", "btn_close", "combo_cam"]:
                return False

            if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                # Проверяем, что клик был в верхней шапке (первые 90 пикселей от верха окна)
                local_y = event.globalPosition().toPoint().y() - self.win.frameGeometry().top()
                if local_y <= 90 and not self.win.isMaximized():
                    self.drag_pos = event.globalPosition().toPoint() - self.win.frameGeometry().topLeft()
                    return True

            elif event.type() == QEvent.MouseMove and self.drag_pos is not None:
                if event.buttons() & Qt.LeftButton:
                    self.win.move(event.globalPosition().toPoint() - self.drag_pos)
                    return True

            elif event.type() == QEvent.MouseButtonRelease:
                self.drag_pos = None

            return False

    drag_filter = DragFilter(window)
    window.installEventFilter(drag_filter)
    # Вешаем фильтр и на главные панели внутри шапки, чтобы они не блокировали клик
    for child_name in ["main_frame", "title_bar", "lbl_title"]:
        child = window.findChild(object, child_name)
        if child:
            child.installEventFilter(drag_filter)

    # 5. Кнопки управления окном (свернуть, развернуть, закрыть)
    btn_close = window.findChild(object, "btn_close")
    btn_min = window.findChild(object, "btn_min")
    btn_max = window.findChild(object, "btn_max")

    if btn_close:
        btn_close.clicked.connect(window.close)
    if btn_min:
        btn_min.clicked.connect(window.showMinimized)

    if btn_max:
        # Запоминаем исходный размер окна и геометрию всех вложенных элементов
        base_w, base_h = window.width(), window.height()
        widgets_geom = {}
        # Ищем только реальные QWidget с именами (игнорируем QBoxLayout и внутренности QComboBox)
        for w_obj in window.findChildren(QWidget):
            if w_obj.objectName() and not w_obj.objectName().startswith("qt_"):
                widgets_geom[w_obj] = w_obj.geometry()

        def apply_scale(scale_x, scale_y):
            for w_obj, orig_rect in widgets_geom.items():
                new_w = int(orig_rect.width() * scale_x)
                new_h = int(orig_rect.height() * scale_y)
                
                # Снимаем жёсткий запрет на изменение размера у круглых кнопок и иконок
                w_obj.setMinimumSize(0, 0)
                w_obj.setMaximumSize(16777215, 16777215)
                
                w_obj.setGeometry(
                    int(orig_rect.x() * scale_x),
                    int(orig_rect.y() * scale_y),
                    new_w,
                    new_h
                )

        def toggle_max():
            if window.isMaximized():
                window.showNormal()
                apply_scale(1.0, 1.0)
            else:
                window.showMaximized()
                screen = window.screen().availableGeometry()
                apply_scale(screen.width() / base_w, screen.height() / base_h)
        btn_max.clicked.connect(toggle_max)

    return window
