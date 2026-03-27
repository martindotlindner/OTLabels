from ultralytics import YOLO, checks

from OTLabels.helpers import machine


def train_basic_model():
    checks()
    # Modell-Wahl nach verfügbarem VRAM:
    #   yolov8m  ~6 GB  – Kompromiss Genauigkeit/Geschwindigkeit
    #   yolov8l  ~8 GB  – empfohlen
    #   yolov8x  ~16 GB – maximale Genauigkeit
    model = YOLO("yolov8l.pt")
    device = get_device()
    model.train(
        data="config/train-config.yaml",
        epochs=200,          # War 1 – ausreichendes Training
        patience=50,         # Early Stopping bei Stagnation
        batch=16,            # Anpassen: 8 für 6 GB, 16 für 8-12 GB, 32 für 16 GB+
        imgsz=1280,          # War 640 – besser für kleine Objekte (Fußgänger, Radfahrer)
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,         # Cosine LR Schedule
        warmup_epochs=5,
        mosaic=1.0,          # Mosaic-Augmentation
        mixup=0.15,
        degrees=10.0,        # Rotation ±10° (Schrägperspektive)
        perspective=0.001,   # Perspektivverzerrung
        hsv_v=0.4,           # Helligkeitsvariation (Tag/Nacht)
        scale=0.5,           # Skalierungsvariation
        device=device,
        project="runs/train",
        name="otc_yolov8l_1280",
        plots=True,
    )


def get_device():
    if machine._has_cuda():
        return 0  # GPU-Index für Ultralytics (int statt "cuda:0")
    return "cpu"


if __name__ == "__main__":
    train_basic_model()
