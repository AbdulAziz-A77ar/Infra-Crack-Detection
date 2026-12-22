# ---- Cell 1: install + keep results safe on Google Drive ----
!pip install -q ultralytics
from google.colab import drive
drive.mount('/content/drive')

# ---- Cell 2: train (Runtime > Change runtime type > T4 GPU first) ----
from ultralytics import YOLO
model = YOLO("yolo26n-seg.pt")                 # pretrained, downloads automatically
model.train(data="crack-seg.yaml",             # dataset downloads automatically (~92 MB)
            epochs=50, imgsz=640, batch=16,
            project="/content/drive/MyDrive/crack", name="v1")

# ---- Cell 3: evaluate on the validation set ----
best = YOLO("/content/drive/MyDrive/crack/v1/weights/best.pt")
metrics = best.val(data="crack-seg.yaml")
print("Mask mAP50:", metrics.seg.map50, " Box mAP50:", metrics.box.map50)

# ---- Cell 4: test on your own photos (upload them to /content/my_photos first) ----
best.predict("/content/my_photos", save=True, conf=0.25)
