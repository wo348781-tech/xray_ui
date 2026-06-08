import json
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
try:
    from PySide5.QtCore import QThread, Qt, pyqtSignal
    from PySide5.QtGui import QPixmap
    from PySide5.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSpinBox,
        QDoubleSpinBox,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    QT_BINDING = "PySide5"
except ImportError:
    from PySide6.QtCore import QThread, Qt, Signal as pyqtSignal
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSpinBox,
        QDoubleSpinBox,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
    QT_BINDING = "PySide6"
from ultralytics import YOLO


KP_NAMES = {
    0: "N", 1: "S", 2: "A", 3: "B", 4: "Pog", 5: "Gn", 6: "Me", 7: "Go",
    8: "ANS", 9: "PNS", 10: "LI1", 11: "UI1", 12: "Or", 13: "Po", 14: "Pogp",
    15: "UL", 16: "LL", 17: "Pt", 18: "Ba", 19: "Co", 20: "Np", 21: "Prn",
    22: "Sn", 23: "Gnp", 24: "Mep", 25: "Cm", 26: "UI0", 27: "L1a", 28: "U6", 29: "L6",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
Point = Tuple[float, float, int]


def normalize_u8(gray: np.ndarray) -> np.ndarray:
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        gray = gray.astype(np.uint8)
    return gray


def apply_clahe_bgr(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = normalize_u8(gray)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    out = clahe.apply(gray)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def roi_box_from_center(cx: float, cy: float, roi: float, width: int, height: int) -> Tuple[int, int, int, int]:
    half = roi / 2.0
    x1 = int((cx - half) * width)
    x2 = int((cx + half) * width)
    y1 = int((cy - half) * height)
    y2 = int((cy + half) * height)
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def encode_pose_line_fullbbox(kpts: List[Point]) -> str:
    parts = ["0", "0.5", "0.5", "1", "1"]
    for x, y, v in kpts:
        parts += [f"{x:.6f}", f"{y:.6f}", str(int(v))]
    return " ".join(parts)


def parse_label_kpts(label_path: Path) -> List[Point]:
    lines = [x.strip() for x in label_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        return []
    parts = lines[0].split()
    if len(parts) < 5:
        raise ValueError(f"Invalid YOLO pose label header: {label_path}")
    rest = parts[5:]
    if len(rest) % 3 != 0:
        raise ValueError(f"Invalid YOLO pose keypoints: {label_path}")
    kpts = []
    for i in range(len(rest) // 3):
        kpts.append((float(rest[i * 3]), float(rest[i * 3 + 1]), int(float(rest[i * 3 + 2]))))
    return kpts


def is_valid(p: Optional[Point]) -> bool:
    if p is None:
        return False
    x, y, v = p
    return v > 0 and not (x == 0.0 and y == 0.0)


def compute_priors_from_labels(project_root: Path, task: str, group: str) -> Tuple[int, Dict[int, Dict]]:
    labels_dir = project_root / "dataset" / task / group / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"Missing labels for fallback priors: {labels_dir}")

    sums: Dict[int, np.ndarray] = {}
    counts: Dict[int, int] = {}
    K = 30
    for label_path in labels_dir.glob("*.txt"):
        kpts = parse_label_kpts(label_path)
        if not kpts:
            continue
        K = max(K, len(kpts))
        for kp, (x, y, v) in enumerate(kpts):
            if v <= 0 or (x == 0.0 and y == 0.0):
                continue
            sums.setdefault(kp, np.array([0.0, 0.0], dtype=np.float64))
            counts[kp] = counts.get(kp, 0) + 1
            sums[kp] += np.array([x, y], dtype=np.float64)

    priors = {}
    for kp in range(K):
        n = counts.get(kp, 0)
        if n:
            mx, my = (sums[kp] / n).tolist()
        else:
            mx, my = 0.0, 0.0
        priors[kp] = {"kp": kp, "mx": float(mx), "my": float(my), "n": int(n)}
    return K, priors


def load_priors(model_root: Path, project_root: Path, task: str, group: str, log) -> Tuple[int, Dict[int, Dict]]:
    candidates = [
        model_root / "priors" / task / group / "kpt_mean_centers.json",
        model_root / "dataset" / task / group / "priors" / "kpt_mean_centers.json",
        project_root / "dataset" / task / group / "priors" / "kpt_mean_centers.json",
    ]
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            K = int(data["kpt_shape"][0])
            return K, {int(x["kp"]): x for x in data["kpts"]}

    log(f"[PRIORS] {task}/{group}: no kpt_mean_centers.json, computing from dataset labels")
    return compute_priors_from_labels(project_root, task, group)


def weights_root(model_root: Path, task: str, group: str) -> Path:
    if task == "chin":
        return model_root / "runs_roi_chin_clahe" / group
    return model_root / "runs_roi_head_clahe" / group


def predict_single_roi(model: YOLO, roi_img: np.ndarray, imgsz: int, conf: float) -> Optional[Tuple[float, float]]:
    result = model.predict(source=roi_img, imgsz=imgsz, conf=conf, verbose=False)
    if not result:
        return None
    r0 = result[0]
    if r0.keypoints is None:
        return None
    xy = getattr(r0.keypoints, "xy", None)
    if xy is None:
        return None
    pts = xy.cpu().numpy()
    if pts.ndim != 3 or pts.shape[0] < 1:
        return None
    pts0 = pts[0]
    confs = getattr(r0.keypoints, "conf", None)
    if confs is not None:
        idx = int(np.argmax(confs.cpu().numpy()[0]))
    else:
        idx = int(np.argmax(np.sum(pts0, axis=1)))
    return float(pts0[idx, 0]), float(pts0[idx, 1])


def run_task(
    image_bgr: np.ndarray,
    model_root: Path,
    project_root: Path,
    task: str,
    group: str,
    roi: float,
    imgsz: int,
    conf: float,
    model_cache: Dict[str, YOLO],
    log,
) -> Tuple[int, Dict[int, Point]]:
    height, width = image_bgr.shape[:2]
    K, priors = load_priors(model_root, project_root, task, group, log)
    root = weights_root(model_root, task, group)
    if not root.exists():
        raise FileNotFoundError(f"Missing weights root: {root}")

    pred: Dict[int, Point] = {}
    for kp in range(K):
        prior = priors.get(kp)
        if not prior or int(prior.get("n", 0)) <= 0:
            continue
        weight_path = root / f"kp_{kp:02d}" / "weights" / "best.pt"
        if not weight_path.exists():
            continue

        x1, y1, x2, y2 = roi_box_from_center(float(prior["mx"]), float(prior["my"]), roi, width, height)
        crop = image_bgr[y1:y2, x1:x2].copy()
        if crop.size == 0:
            continue
        crop = apply_clahe_bgr(crop)

        cache_key = str(weight_path)
        if cache_key not in model_cache:
            log(f"[LOAD] {task}/{group}/kp_{kp:02d}")
            model_cache[cache_key] = YOLO(cache_key)
        else:
            log(f"[RUN] {task}/{group}/kp_{kp:02d}")

        xy = predict_single_roi(model_cache[cache_key], crop, imgsz, conf)
        if xy is None:
            continue
        px = x1 + xy[0]
        py = y1 + xy[1]
        pred[kp] = (float(np.clip(px / width, 0.0, 1.0)), float(np.clip(py / height, 0.0, 1.0)), 2)
    return K, pred


def merge_preds(K: int, head: Dict[int, Point], chin: Dict[int, Point]) -> List[Point]:
    merged: List[Point] = []
    for kp in range(K):
        c = chin.get(kp)
        h = head.get(kp)
        if is_valid(c):
            merged.append(c)
        elif is_valid(h):
            merged.append(h)
        else:
            merged.append((0.0, 0.0, 0))
    return merged


def draw_points(image_bgr: np.ndarray, points: List[Point]) -> np.ndarray:
    out = image_bgr.copy()
    height, width = out.shape[:2]
    radius = max(3, int(round(min(width, height) / 280)))
    font_scale = max(0.45, min(width, height) / 1200.0)
    for kp, (x, y, v) in enumerate(points):
        if v <= 0 or (x == 0.0 and y == 0.0):
            continue
        px = int(round(x * width))
        py = int(round(y * height))
        cv2.circle(out, (px, py), radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (px, py), radius, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            out,
            KP_NAMES.get(kp, str(kp)),
            (px + 6, py - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def collect_input_images(path: Path) -> List[Path]:
    if path.is_file() and path.suffix.lower() in IMG_EXTS:
        return [path]
    if path.is_dir():
        return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS], key=lambda p: p.name)
    return []


class InferWorker(QThread):
    log_msg = pyqtSignal(str)
    done = pyqtSignal(str, str, int)
    failed = pyqtSignal(str)

    def __init__(
        self,
        input_path: str,
        out_dir: str,
        model_root: str,
        project_root: str,
        head_group: str,
        chin_group: str,
        use_head: bool,
        use_chin: bool,
        roi: float,
        imgsz: int,
        conf: float,
    ):
        super().__init__()
        self.input_path = input_path
        self.out_dir = out_dir
        self.model_root = model_root
        self.project_root = project_root
        self.head_group = head_group
        self.chin_group = chin_group
        self.use_head = use_head
        self.use_chin = use_chin
        self.roi = roi
        self.imgsz = imgsz
        self.conf = conf

    def log(self, text: str) -> None:
        self.log_msg.emit(text)

    def run(self) -> None:
        try:
            input_path = Path(self.input_path)
            out_dir = Path(self.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            images = collect_input_images(input_path)
            if not images:
                raise FileNotFoundError(f"No supported images found: {input_path}")

            model_root = Path(self.model_root)
            project_root = Path(self.project_root)
            model_cache: Dict[str, YOLO] = {}
            last_img = ""
            last_txt = ""
            processed_count = 0

            for index, img_path in enumerate(images, start=1):
                self.log(f"[IMAGE {index}/{len(images)}] {img_path}")
                img = cv2.imread(str(img_path))
                if img is None:
                    self.log(f"[ERROR] failed to read: {img_path}")
                    continue

                K = 30
                head_pred: Dict[int, Point] = {}
                chin_pred: Dict[int, Point] = {}
                if self.use_head:
                    self.log(f"[HEAD] {self.head_group}")
                    K_head, head_pred = run_task(
                        img, model_root, project_root, "head", self.head_group,
                        self.roi, self.imgsz, self.conf, model_cache, self.log
                    )
                    K = max(K, K_head)
                if self.use_chin:
                    self.log(f"[CHIN] {self.chin_group}")
                    K_chin, chin_pred = run_task(
                        img, model_root, project_root, "chin", self.chin_group,
                        self.roi, self.imgsz, self.conf, model_cache, self.log
                    )
                    K = max(K, K_chin)

                merged = merge_preds(K, head_pred, chin_pred)
                out_img = out_dir / f"{img_path.stem}_landmarks.jpg"
                out_txt = out_dir / f"{img_path.stem}_pred.txt"
                if not cv2.imwrite(str(out_img), draw_points(img, merged)):
                    raise OSError(f"OpenCV could not write output image: {out_img}")
                out_txt.write_text(encode_pose_line_fullbbox(merged) + "\n", encoding="utf-8")
                last_img = str(out_img)
                last_txt = str(out_txt)
                processed_count += 1

            if processed_count == 0:
                raise RuntimeError("No input images were processed successfully.")
            self.done.emit(last_img, last_txt, processed_count)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Xray Landmark Inference - {QT_BINDING}")
        self.resize(1120, 760)
        self.worker: Optional[InferWorker] = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        root = QHBoxLayout(central)

        left = QVBoxLayout()
        root.addLayout(left, 0)
        form_box = QGroupBox("Inference")
        form = QFormLayout(form_box)

        self.input_edit = QLineEdit()
        form.addRow("Input image/folder", self._row(self.input_edit, self._button("Browse Image", self.pick_image), self._button("Folder", self.pick_folder)))

        self.out_edit = QLineEdit(r"D:\xray_ui_output")
        form.addRow("Output", self._row(self.out_edit, self._button("Browse", self.pick_out_dir)))

        self.model_edit = QLineEdit(r"D:\weight")
        form.addRow("Weight root", self._row(self.model_edit, self._button("Browse", self.pick_model_root)))

        self.project_edit = QLineEdit(r"D:\project")
        form.addRow("Project root", self._row(self.project_edit, self._button("Browse", self.pick_project_root)))

        self.use_head = QCheckBox("Use head")
        self.use_head.setChecked(True)
        self.head_combo = QComboBox()
        self.head_combo.addItems([f"group_{i}" for i in range(4)])
        form.addRow(self.use_head, self.head_combo)

        self.use_chin = QCheckBox("Use chin")
        self.use_chin.setChecked(True)
        self.chin_combo = QComboBox()
        self.chin_combo.addItems([f"group_{i}" for i in range(4)])
        form.addRow(self.use_chin, self.chin_combo)

        self.roi_spin = QDoubleSpinBox()
        self.roi_spin.setRange(0.03, 0.8)
        self.roi_spin.setDecimals(3)
        self.roi_spin.setSingleStep(0.01)
        self.roi_spin.setValue(0.16)
        form.addRow("ROI", self.roi_spin)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 2048)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(256)
        form.addRow("Image size", self.imgsz_spin)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        form.addRow("Confidence", self.conf_spin)

        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run_infer)
        form.addRow(self.run_btn)
        left.addWidget(form_box)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        left.addWidget(self.log, 1)

        right = QVBoxLayout()
        root.addLayout(right, 1)
        self.preview = QLabel("Output preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 640)
        self.preview.setStyleSheet("QLabel { background: #111; color: #aaa; border: 1px solid #444; }")
        right.addWidget(self.preview, 1)
        self.output_label = QLabel("")
        self.output_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.output_label)
        self.setCentralWidget(central)

    def _button(self, text: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.clicked.connect(slot)
        return btn

    def _row(self, edit: QLineEdit, *buttons: QPushButton) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        for btn in buttons:
            layout.addWidget(btn)
        return widget

    def pick_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select image", "", "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)")
        if path:
            self.input_edit.setText(path)

    def pick_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select image folder", self.input_edit.text())
        if path:
            self.input_edit.setText(path)

    def pick_out_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select output directory", self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    def pick_model_root(self):
        path = QFileDialog.getExistingDirectory(self, "Select weight root", self.model_edit.text())
        if path:
            self.model_edit.setText(path)

    def pick_project_root(self):
        path = QFileDialog.getExistingDirectory(self, "Select project root", self.project_edit.text())
        if path:
            self.project_edit.setText(path)

    def run_infer(self):
        if self.worker and self.worker.isRunning():
            return
        if not self.input_edit.text().strip():
            QMessageBox.warning(self, "Missing input", "Please select an image or image folder.")
            return
        if not self.use_head.isChecked() and not self.use_chin.isChecked():
            QMessageBox.warning(self, "No task", "Select head, chin, or both.")
            return

        self.log.clear()
        self.output_label.clear()
        self.preview.setText("Running...")
        self.run_btn.setEnabled(False)
        self.worker = InferWorker(
            self.input_edit.text().strip(),
            self.out_edit.text().strip(),
            self.model_edit.text().strip(),
            self.project_edit.text().strip(),
            self.head_combo.currentText(),
            self.chin_combo.currentText(),
            self.use_head.isChecked(),
            self.use_chin.isChecked(),
            float(self.roi_spin.value()),
            int(self.imgsz_spin.value()),
            float(self.conf_spin.value()),
        )
        self.worker.log_msg.connect(self.log.append)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def on_done(self, image_path: str, label_path: str, count: int):
        self.run_btn.setEnabled(True)
        self.log.append(f"[DONE] processed {count} image(s)")
        self.output_label.setText(f"Last image: {image_path}\nLast label: {label_path}")
        pix = QPixmap(image_path)
        if not pix.isNull():
            self.preview.setPixmap(pix.scaled(self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def on_failed(self, error: str):
        self.run_btn.setEnabled(True)
        self.preview.setText("Failed")
        self.log.append(error)
        QMessageBox.critical(self, "Inference failed", error)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    if hasattr(app, "exec_"):
        sys.exit(app.exec_())
    sys.exit(app.exec())
