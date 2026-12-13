"""Step 2 on Kaggle: build the datasets, train both models and test them on held-out images.

Detector  YOLO11s, one class "bottle". Trained on four public labelled datasets plus
          pseudo-labelled frames of real bottling lines (step 1). Tested only on the
          held-out split of the human-labelled datasets.
Inspector YOLO11s-cls on bottle crops: good / no_cap / low_fill. Labels come from the
          dataset annotations (see LABELS below). Tested on the held-out split.
"""
import glob
import os as _os
_os.environ.setdefault("DET_MODEL", "yolo11n.pt")
_os.environ.setdefault("TRAIN_CLS", "0")
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

W = "/kaggle/working"
DET_MODEL = os.environ.get("DET_MODEL", "yolo11s.pt")
TRAIN_CLS = os.environ.get("TRAIN_CLS", "1") == "1"
DET, CLS = f"{W}/det", f"{W}/cls"
OUT = f"{W}/out"
for d in (DET, CLS, OUT):
    os.makedirs(d, exist_ok=True)
# ---------------------------------------------------------------- step 1: pseudo-label line frames (train only)
import torchvision  # noqa: E402
from ultralytics import YOLOE  # noqa: E402

frames = sorted(glob.glob("/kaggle/input/**/factoryeye-line-frames/**/*.jpg", recursive=True))
print("frames", len(frames), flush=True)
coco = YOLO("yolo11x.pt")
yoloe = YOLOE("yoloe-11l-seg.pt")
# round 2 of self-training: the first fine-tuned detector is a third labeller (it knows line footage better)
_tw = glob.glob("/kaggle/input/**/teacher_v1.pt", recursive=True)
teacher = YOLO(_tw[0]) if _tw else None
print("teacher", _tw, flush=True)
yoloe.set_classes(["bottle"], yoloe.get_text_pe(["bottle"]))
os.makedirs(f"{W}/pseudo/labels", exist_ok=True)
stats = []
prev = []
for i, f in enumerate(frames):
    im = cv2.imread(f)
    h, w = im.shape[:2]
    boxes, scores = [], []
    r = coco.predict(im, imgsz=1280, conf=0.30, classes=[39], verbose=False)[0]
    boxes += r.boxes.xyxy.cpu().tolist(); scores += r.boxes.conf.cpu().tolist()
    r = yoloe.predict(im, imgsz=1280, conf=0.30, verbose=False)[0]
    boxes += r.boxes.xyxy.cpu().tolist(); scores += r.boxes.conf.cpu().tolist()
    if teacher is not None:
        r = teacher.predict(im, imgsz=1280, conf=0.40, verbose=False)[0]
        boxes += r.boxes.xyxy.cpu().tolist(); scores += r.boxes.conf.cpu().tolist()
    keep = []
    if boxes:
        b = torch.tensor(boxes); s = torch.tensor(scores)
        keep = torchvision.ops.nms(b, s, 0.5).tolist()
        # drop huge boxes (whole machine) and slivers
        keep = [k for k in keep if (b[k, 2] - b[k, 0]) * (b[k, 3] - b[k, 1]) < 0.5 * w * h and (b[k, 3] - b[k, 1]) > 8]
    name = os.path.splitext(os.path.basename(f))[0]
    with open(f"{W}/pseudo/labels/{name}.txt", "w") as fh:
        for k in keep:
            x1, y1, x2, y2 = boxes[k]
            fh.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
    stats.append((name, len(keep)))
    if i % 25 == 0:
        v = im.copy()
        for k in keep:
            x1, y1, x2, y2 = map(int, boxes[k]); cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 0), 2)
        prev.append(cv2.resize(v, (480, 270)))
json.dump(stats, open(f"{W}/pseudo/stats.json", "w"))
print("frames with boxes:", sum(1 for _, n in stats if n), "boxes:", sum(n for _, n in stats), flush=True)
while len(prev) % 4:
    prev.append(np.zeros_like(prev[0]))
for p in range(0, len(prev), 24):
    blk = prev[p:p + 24]
    while len(blk) % 4:
        blk.append(np.zeros_like(prev[0]))
    cv2.imwrite(f"{W}/pseudo/preview_{p // 24}.jpg", np.vstack([np.hstack(blk[i:i + 4]) for i in range(0, len(blk), 4)]))

for f in glob.glob(f"{W}/pseudo/preview_*.jpg"):
    shutil.copy(f, f"{OUT}/pseudo_{os.path.basename(f)}")
del coco, yoloe, teacher
torch.cuda.empty_cache()

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
random.seed(0)


def find_root(key):
    c = [p for p in glob.glob("/kaggle/input/**/", recursive=True) if key in p.lower()]
    c.sort(key=len)
    print("root", key, c[:1], flush=True)
    return c[0]


def h01(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_of(path, val_frac=0.15, test_frac=0.15, has_test=None):
    p = path.replace("\\", "/").lower()
    r = h01(os.path.basename(p))
    if "/test/" in p:
        return "test"
    if "/valid/" in p or "/val/" in p:
        if has_test:
            return "val"
        return "test" if r < 0.5 else "val"
    if "/train/" in p:
        return "train"
    return "test" if r < test_frac else ("val" if r < test_frac + val_frac else "train")


def label_for(img):
    p = img.replace("\\", "/")
    cands = []
    if "/images/" in p:
        i = p.rfind("/images/")
        cands.append(p[:i] + "/labels/" + p[i + 8:])
    cands.append(p)
    for c in cands:
        t = os.path.splitext(c)[0] + ".txt"
        if os.path.exists(t):
            return t
    return None


def read_boxes(txt):
    out = []
    for line in open(txt):
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0]))
        xs = list(map(float, v[1:]))
        if len(xs) > 4:  # polygon -> box
            pts = np.array(xs[: len(xs) // 2 * 2]).reshape(-1, 2)
            x1, y1 = pts.min(0)
            x2, y2 = pts.max(0)
            xs = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
        out.append((c, *xs[:4]))
    return out


# ---------------------------------------------------------------- sources
SRC = {
    "water": find_root("water-bottle-defect"),
    "bigcola": find_root("big-cola"),
    "bottlecap": find_root("bottle-cap/"),
    "industrial": find_root("industrial-inspection-system"),
}
BOTTLE_CLASSES = {"water": {0, 1}, "bigcola": {0, 1, 2, 3, 4}, "bottlecap": {0, 1}, "industrial": {0}}
BIGCOLA = {0: "good", 1: "low_fill", 2: "no_cap", 3: "good"}       # 4 crooked_cap is left out
BOTTLECAP = {0: "good", 1: "no_cap"}
WATER = {"good": "good", "no_cap": "no_cap", "underfilled": "low_fill"}  # other defect types left out


def items(src):
    root = SRC[src]
    imgs = [f for f in glob.glob(root + "**/*", recursive=True) if f.lower().endswith(IMG_EXT)]
    has_test = any("/test/" in f.replace("\\", "/").lower() for f in imgs)
    out = []
    for f in sorted(imgs):
        t = label_for(f)
        if t is None:
            continue
        out.append((f, t, split_of(f, has_test=has_test)))
    return out


stats = {}
crops_meta = []
for src in SRC:
    its = items(src)
    stats[src] = {s: sum(1 for x in its if x[2] == s) for s in ("train", "val", "test")}
    print(src, len(its), stats[src], flush=True)
    for f, t, sp in its:
        im = cv2.imread(f)
        if im is None:
            continue
        h, w = im.shape[:2]
        bx = read_boxes(t)
        name = f"{src}_{hashlib.md5(f.encode()).hexdigest()[:10]}"
        os.makedirs(f"{DET}/images/{sp}", exist_ok=True)
        os.makedirs(f"{DET}/labels/{sp}", exist_ok=True)
        if max(h, w) > 1280:
            s = 1280 / max(h, w)
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]
        cv2.imwrite(f"{DET}/images/{sp}/{name}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        bottles = [b for b in bx if b[0] in BOTTLE_CLASSES[src]]
        with open(f"{DET}/labels/{sp}/{name}.txt", "w") as fh:
            for c, x, y, bw, bh in bottles:
                fh.write(f"0 {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
        # ---- quality labels per bottle
        base = os.path.basename(f).lower()
        for c, x, y, bw, bh in bottles:
            st = None
            if src == "water":
                pre = next((k for k in WATER if base.startswith(k)), None)
                st = WATER.get(pre) if pre else None
                if len(bottles) > 1:
                    st = None  # defect regions cannot be tied to one bottle
            elif src == "bigcola":
                st = BIGCOLA.get(c)
            elif src == "bottlecap":
                st = BOTTLECAP.get(c)
            elif src == "industrial":
                x1, y1, x2, y2 = x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2
                caps = [b for b in bx if b[0] == 1 and x1 <= b[1] <= x2 and y1 - 0.02 <= b[2] <= y1 + 0.35 * bh]
                liq = [b for b in bx if b[0] == 3 and x1 <= b[1] <= x2 and y1 <= b[2] <= y2]
                fill = max([(y2 - (b[2] - b[4] / 2)) / bh for b in liq], default=0.0)
                st = "no_cap" if not caps else ("low_fill" if fill < 0.55 else "good")
            if st is None:
                continue
            px, py = bw * 0.08, bh * 0.08
            X1, Y1 = int(max(0, (x - bw / 2 - px) * w)), int(max(0, (y - bh / 2 - py) * h))
            X2, Y2 = int(min(w, (x + bw / 2 + px) * w)), int(min(h, (y + bh / 2 + py) * h))
            if X2 - X1 < 12 or Y2 - Y1 < 24:
                continue
            cp = im[Y1:Y2, X1:X2]
            d = f"{CLS}/{'val' if sp == 'val' else sp}/{st}"
            os.makedirs(d, exist_ok=True)
            k = len(crops_meta)
            cv2.imwrite(f"{d}/{name}_{k}.jpg", cp)
            crops_meta.append((src, sp, st))

# pseudo-labelled factory frames: train split only
# Frames from the brewery shoot that the two Pexels demo clips come from (Pexels 38806xxx, same
# photographer and machines) are left out, so the demo lines are scenes the detector has never seen.
EXCLUDE_PREFIXES = ("388060",)
pl = [t for t in glob.glob(f"{W}/pseudo/labels/*.txt") if not os.path.basename(t).startswith(EXCLUDE_PREFIXES)]
frames = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob("/kaggle/input/**/factoryeye-line-frames/**/*.jpg", recursive=True)}
n_pl = 0
for t in pl:
    name = os.path.splitext(os.path.basename(t))[0]
    if name not in frames or os.path.getsize(t) == 0:
        continue
    shutil.copy(frames[name], f"{DET}/images/train/pl_{name}.jpg")
    shutil.copy(t, f"{DET}/labels/train/pl_{name}.txt")
    n_pl += 1
stats["pseudo_frames_train"] = n_pl
print("pseudo frames", n_pl, flush=True)
cls_counts = {}
for src, sp, st in crops_meta:
    cls_counts.setdefault(sp, {}).setdefault(st, 0)
    cls_counts[sp][st] += 1
stats["classifier_crops"] = cls_counts
print("cls crops", cls_counts, flush=True)
json.dump(stats, open(f"{OUT}/data_stats.json", "w"), indent=2)

# crop previews per class
for st in ("good", "no_cap", "low_fill"):
    fs = sorted(glob.glob(f"{CLS}/train/{st}/*.jpg"))
    random.shuffle(fs)
    tiles = [cv2.resize(cv2.imread(f), (96, 192)) for f in fs[:40]]
    if tiles:
        while len(tiles) % 10:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(f"{OUT}/crops_{st}.jpg", np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))



# Bottles on a running line are motion-blurred; the labelled datasets are mostly sharp product photos.
# Half of the training images get an extra copy with linear motion blur along the direction of travel.
def motion_blur(im, length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(im, -1, k / max(k.sum(), 1e-6))


rng = random.Random(1)
n_mb = 0
for f in sorted(glob.glob(f"{DET}/images/train/*.jpg")):
    if rng.random() > 0.5:
        continue
    im = cv2.imread(f)
    L = max(3, int(im.shape[1] * rng.uniform(0.01, 0.04)))
    ang = rng.uniform(-15, 15) if rng.random() < 0.85 else rng.uniform(75, 105)
    n = os.path.basename(f)[:-4]
    cv2.imwrite(f"{DET}/images/train/mb_{n}.jpg", motion_blur(im, L, ang), [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(f"{DET}/labels/train/{n}.txt", f"{DET}/labels/train/mb_{n}.txt")
    n_mb += 1
stats["motion_blur_copies"] = n_mb
json.dump(stats, open(f"{OUT}/data_stats.json", "w"), indent=2)
print("motion blur copies", n_mb, flush=True)

yaml.safe_dump({"path": DET, "train": "images/train", "val": "images/val", "test": "images/test",
                "names": {0: "bottle"}}, open(f"{W}/det.yaml", "w"))

ngpu = torch.cuda.device_count()
dev = list(range(ngpu)) if ngpu > 1 else 0
print("GPUs", ngpu, flush=True)

# ---------------------------------------------------------------- detector
t0 = time.time()
YOLO(DET_MODEL).train(data=f"{W}/det.yaml", imgsz=640, epochs=70, batch=32, device=dev, workers=4, hsv_h=0.1,
                         optimizer="AdamW", lr0=1e-3, cos_lr=True, close_mosaic=10, patience=20,
                         project=f"{W}/runs", name="det", exist_ok=True, plots=True)
det_h = (time.time() - t0) / 3600
best = f"{W}/runs/det/weights/best.pt"
m = YOLO(best)
res = {"train_hours": round(det_h, 2)}
for sp in ("val", "test"):
    r = m.val(data=f"{W}/det.yaml", split=sp, imgsz=640, batch=16, device=0, plots=(sp == "test"),
              project=f"{W}/runs", name=f"det_{sp}", exist_ok=True)
    res[sp] = {"mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
               "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4)}
# per-source test scores
for src in SRC:
    d = f"{W}/det_{src}"
    os.makedirs(f"{d}/images", exist_ok=True)
    os.makedirs(f"{d}/labels", exist_ok=True)
    fs = glob.glob(f"{DET}/images/test/{src}_*.jpg")
    for f in fs:
        n = os.path.basename(f)[:-4]
        os.symlink(f, f"{d}/images/{n}.jpg")
        os.symlink(f"{DET}/labels/test/{n}.txt", f"{d}/labels/{n}.txt")
    if not fs:
        continue
    yaml.safe_dump({"path": d, "train": "images", "val": "images", "names": {0: "bottle"}}, open(f"{d}.yaml", "w"))
    r = m.val(data=f"{d}.yaml", imgsz=640, batch=16, device=0, plots=False, project=f"{W}/runs", name=f"src_{src}",
              exist_ok=True)
    res[f"test_{src}"] = {"images": len(fs), "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4)}
print("DET", res, flush=True)
json.dump(res, open(f"{OUT}/det_metrics_{DET_MODEL[:-3]}.json", "w"), indent=2)
shutil.copy(best, f"{OUT}/bottle_{DET_MODEL[:-3]}.pt")
for f in ("results.png", "results.csv", "BoxPR_curve.png", "val_batch0_pred.jpg", "labels.jpg"):
    for p in glob.glob(f"{W}/runs/det*/{f}"):
        shutil.copy(p, f"{OUT}/det_{os.path.basename(os.path.dirname(p))}_{f}")

# ---------------------------------------------------------------- inspector
if not TRAIN_CLS:
    print("done (detector only)", flush=True)
    sys.exit(0)
t0 = time.time()
YOLO("yolo11s-cls.pt").train(data=CLS, imgsz=224, epochs=40, batch=64, device=0, workers=4, patience=15,
                             project=f"{W}/runs", name="cls", exist_ok=True, plots=True)
cls_h = (time.time() - t0) / 3600
cbest = f"{W}/runs/cls/weights/best.pt"
cm = YOLO(cbest)
names = cm.names
y_true, y_pred = [], []
for st in names.values():
    for f in sorted(glob.glob(f"{CLS}/test/{st}/*.jpg")):
        p = cm.predict(f, imgsz=224, verbose=False)[0]
        y_true.append(st)
        y_pred.append(names[int(p.probs.top1)])
labels = list(names.values())
conf = [[sum(1 for t, p in zip(y_true, y_pred) if t == a and p == b) for b in labels] for a in labels]
per = {}
for i, a in enumerate(labels):
    tp = conf[i][i]
    fn = sum(conf[i]) - tp
    fp = sum(conf[j][i] for j in range(len(labels))) - tp
    per[a] = {"support": sum(conf[i]), "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
              "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0}
acc = sum(conf[i][i] for i in range(len(labels))) / max(1, len(y_true))
cres = {"train_hours": round(cls_h, 2), "test_accuracy": round(acc, 4), "labels": labels, "confusion": conf,
        "per_class": per, "test_images": len(y_true)}
print("CLS", cres, flush=True)
json.dump(cres, open(f"{OUT}/cls_metrics.json", "w"), indent=2)
shutil.copy(cbest, f"{OUT}/quality_yolo11s-cls.pt")
for p in glob.glob(f"{W}/runs/cls/*.png"):
    shutil.copy(p, f"{OUT}/cls_{os.path.basename(p)}")
shutil.rmtree(DET, ignore_errors=True)
shutil.rmtree(CLS, ignore_errors=True)
for d in glob.glob(f"{W}/det_*"):
    shutil.rmtree(d, ignore_errors=True)
print("done", flush=True)
