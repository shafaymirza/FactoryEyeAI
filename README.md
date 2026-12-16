<div align="center">

# FactoryEye AI

**A bottle counter for real production lines.** It counts every bottle once as it passes a line on the screen, shows throughput per minute, raises a line stop alert when bottles stop coming, and flags missing caps and low fill when the camera is close enough to judge.

<img src="assets/demo.gif" width="760" alt="FactoryEye counting bottles on a conveyor, with a running total and the bottles per minute beside the video">

[Watch the 30 second demo](https://github.com/shafaymirza/FactoryEyeAI/releases/download/v1.0/FactoryEyeAI_demo.mp4)

<sub>An edited demo built by <code>tools/make_reel.py</code>. The boxes, counts, rates and the stop alert come from the same detector, tracker, counter and line statistics as the app, drawn on a larger panel that is readable on a phone. Some shots are slowed down or cropped.</sub>

</div>

## Try it

```bash
git clone https://github.com/shafaymirza/FactoryEyeAI
cd FactoryEyeAI
pip install -e .

factoryeye run line.mp4 --line 0.6,0.2,0.6,0.9 --show    # live window, press q to stop
factoryeye run line.mp4 --line 0.6,0.2,0.6,0.9           # annotated.mp4 + events.csv + summary.json in runs/line
factoryeye run line.mp4 --no-inspect --stop-after 2      # count only, stop alert after 2 s without a bottle
```

The counting line is given as fractions of the frame (x1,y1,x2,y2). Lines for the demo clips are in `configs/lines.yaml`. Python 3.10 or newer, no GPU needed.

## How it works

| Step | What happens |
|---|---|
| 1. Detect | YOLO11n, fine-tuned on Kaggle to find bottles, looks at every frame. A YOLO11s version is included too (`weights/bottle_yolo11s.pt`) |
| 2. Track | ByteTrack gives each bottle an ID. On a fast line a bottle moves almost its own width between frames, so the tracker accepts a much smaller box overlap than its default (`src/factoryeye/bytetrack_fastline.yaml`) |
| 3. Count | A bottle is counted once, when the centre of its track crosses the line |
| 4. Inspect | A YOLO11s classifier looks at each bottle near the line in several frames: good, no cap or low fill. A reject needs at least 3 frames and a mean confidence of 0.75 |
| 5. Line stats | Running totals, throughput over the last 60 s, bottles per 2 s chart, and a line stop alert after a set time with no bottle |

Each run writes `events.csv` (one row per bottle: time, track, status, confidence) and `summary.json`.

## Results

### Counting on real line footage

I counted every bottle crossing the line by hand, frame by frame, in three clips the detector never trained on (`configs/ground_truth.yaml` lists the frame of every crossing). Each count from FactoryEye is matched to a hand-counted crossing within 0.5 s, so a missed bottle and a double count cannot cancel out.

| Clip | Line speed | Hand count | FactoryEye | Matched | Extra | Missed |
|---|---|---|---|---|---|---|
| Conveyor into the filler (Pexels 38806022) | about 340/min | 71 | **71** | 71 | 0 | 0 |
| Bottle orienter (YouTube XvndR1MhcNQ) | about 180/min | 88 | **88** | 88 | 0 | 0 |
| Rotary table (Pexels 38806025) | about 330/min | 61 | 42 | 41 | 1 | 20 |
| **All** | | **220** | **201** | **200** | 1 | 20 |

With the default YOLO11n detector, 200 of 220 crossings are matched (recall 90.9%, precision 99.5%), and the total count is within 8.6% of the hand count. The two lines in the demo video are exact. The rotary table is the hard case: the bottles at the line are heavily motion-blurred and the detector misses about a third of them. It is in the table but not in the demo video. On the orienter the line runs empty at the end, and the stop alert fires there and nowhere else.

The larger YOLO11s detector gives the same result on the two demo lines (71 and 88) and 39 on the rotary table (198 in all, no extra counts), at about two thirds of the speed, so the smaller model is the default.

Honest note on tuning: the detection threshold (0.20) and the tracker setting were chosen while looking at these same three clips, as I had no other hand-counted footage. They are one global setting, not per clip.

### Detector on held-out images

Held-out test split of the four labelled datasets (260 images, never used in training).

| | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Bottle detector, YOLO11n at 640 (default) | 0.980 | 0.963 | 1.000 | 0.980 |
| Bottle detector, YOLO11s at 640 | 0.990 | 0.974 | 0.993 | 0.989 |

These are clean photos and close to the ceiling. The counting test above is the real test.

### Cap and fill check on held-out images

221 held-out bottle crops from the labelled datasets. Accuracy 89.6%.

| Class | Test crops | Precision | Recall |
|---|---|---|---|
| Good | 120 | 0.92 | 0.91 |
| Low fill | 49 | 0.98 | 0.98 |
| No cap | 52 | 0.77 | 0.79 |

<img src="assets/inspector_confusion.png" width="420" alt="Confusion matrix of the cap and fill classifier on held-out crops">

**Not proven on a moving line.** I found no freely licensed footage of a real line with real missing caps or underfilled bottles, so the demo shows this check on held-out test photos only. I also tried the classifier on new line footage with large, clearly capped bottles, and it often called them "No cap". It learned from a few photo sets and does not carry over to a new camera and bottle type by itself, so retrain it on your own line before trusting a reject. The counting does not depend on it. FactoryEye only judges bottles at least 200 pixels tall (`min_inspect_px`) and marks smaller ones "Not checked"; use `--no-inspect` to switch the check off.

## Known limits

- Heavy motion blur at high line speed still costs detections (rotary table above). A faster shutter or a camera closer to the line would help more than a bigger model.
- The cap and fill check does not transfer to unseen lines without retraining (see above), and it needs a close view. With a camera at normal line-overview distance it reports bottles as not checked.
- No-cap is the weakest class (0.77 precision on held-out crops). One frame cannot flag a bottle: it needs 3 frames and a 0.75 mean confidence.
- The live window runs on a laptop CPU at about 13 to 14 frames per second (YOLO11n, 1440x810 window), so 25 and 30 fps video plays about half as fast as real time in the app (the demo video is rendered offline). Every frame is processed; none are skipped, because skipping frames on a fast line breaks tracking. The footer of the dashboard shows the processing speed next to the video frame rate.
- Counts are only as good as the line position. Put it where bottles are separated and fully visible.

## Train it yourself

Training runs as one Kaggle script, `kaggle/train/train.py` (a T4 GPU, about 40 minutes):

1. Builds a one-class "bottle" detection set from the four labelled datasets, split 70/15/15 per source with a fixed hash.
2. Pseudo-labels 1,726 frames from freely licensed line videos (`tools/extract_frames.py`) with three models: COCO YOLO11x, YOLOE-11L with the text prompt "bottle", and the first fine-tuned FactoryEye detector, merged with NMS. These frames are used for training only, and never for any reported score. Frames from the brewery shoot the two Pexels test clips come from are left out entirely. (That first detector had seen 58 of those frames; it only labels other footage here, so the final detector never sees the brewery.)
3. Adds a motion-blurred copy of half the training images, since bottles on a running line are blurred and the datasets are mostly sharp photos.
4. Trains YOLO11s for 70 epochs at 640, then the YOLO11s-cls cap and fill classifier on bottle crops at 224. `kaggle/train_nano` is the same script for the YOLO11n detector.

```bash
python tools/extract_frames.py          # frames from data/footage, skipping configs/clips.yaml
kaggle kernels push -p kaggle/train
python tools/frame_sheets.py VIDEO --box 0.4,0.3,0.6,0.7   # hand-count helper: every frame around the line
python tools/slitscan.py VIDEO                             # hand-count helper: one stripe per bottle
factoryeye eval                                            # counting table against configs/ground_truth.yaml
python tools/make_reel.py                                  # rebuild the demo video (needs the footage in data/ and ffmpeg)
pytest
```

Class mapping for the cap and fill classifier: Big Cola "Perfect" and "no label" are good, "empty" is low fill, "no cap" is no cap; Water Bottle "good", "no_cap" and "underfilled" images with one bottle; Bottle Cap "capped" and "uncapped"; Industrial Inspection uses the cap and liquid boxes inside each bottle (no cap, or liquid below 55% of the bottle, is a reject).

## Credits

Demo and evaluation footage:
- [Automated Beer Bottle Production Line](https://www.pexels.com/video/automated-beer-bottle-production-line-38806022/) and [Modern Brewery Bottling Line Operation](https://www.pexels.com/video/modern-brewery-bottling-line-operation-38806025/) by Kiwi and Camera, Pexels licence
- [MSA Flaschenausrichter / Bottle Orienter](https://www.youtube.com/watch?v=XvndR1MhcNQ) by Michael Stapf, YouTube, CC BY
- Demo only: [Complete PET Bottle Filling Line](https://www.youtube.com/watch?v=t-3B_AgCQyU) by PET Technologies and [Automatic Glass Bottle Beer Filling Line](https://www.youtube.com/watch?v=bWdO10wH0QM) by PESTOPACK, YouTube, CC BY. Neither video was used in training, though other videos from both channels were.

Footage in the demo is cropped, cut, partly slowed down and has overlays added.

Datasets:
- [Big Cola Bottles Dataset for YOLO Quality Control](https://www.kaggle.com/datasets/youssefeldemerdashh/big-cola-bottles-dataset-for-yolo-quality-control), Apache 2.0
- [Water Bottle Defect Level Detection Dataset](https://www.kaggle.com/datasets/jihadakbr/water-bottle-defect-level-detection-dataset), MIT
- [Bottle Cap](https://universe.roboflow.com/aitech-a6cge/bottle-cap-wqcu3/dataset/3) by aitech, via [Kaggle](https://www.kaggle.com/datasets/uzairahmad1434/bottle-cap), CC BY 4.0
- [Industrial Inspection System](https://www.kaggle.com/datasets/dhiaalhemdani/industrial-inspection-system), MIT
- Training frames from 51 CC BY YouTube videos and 13 Pexels clips, listed with their channels in [docs/training_footage.md](docs/training_footage.md)

Models: [YOLO11, YOLOE and ByteTrack in Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0

License AGPL-3.0. Built by [Shafay Mirza](https://github.com/shafaymirza).
