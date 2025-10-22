Here’s a **README.md** file tailored for your pipeline — explaining your `adv.py` segregation model and how it integrates with your Multi-Scale Vision Transformer (MSViT) behavior classifier:

---

# 🎯 Student Behavior Segmentation & Classification Pipeline

## 🧩 Overview

This project performs **automated student behavior analysis** from classroom videos using a **two-stage pipeline**:

1. **Segmentation & Tracking (this script — `adv.py`)**

   * Detects, tracks, and crops each individual student from classroom video feeds.
   * Outputs high-quality **10-second person clips** with metadata.
2. **Behavior Classification (Multi-Scale Vision Transformer - MSViT)**

   * Takes the cropped clips as input.
   * Classifies behavior into **Engaged**, **Distracted**, or **Disruptive** categories.

---

## 🧠 Behavior Classes

### **Class 1: ENGAGED BEHAVIORS**

* Attentive Posture (upright, leaning forward)
* Eye Contact (looking at teacher/board/materials)
* Note-Taking / Typing
* Hand Raising
* Active Listening (nodding, focused expression)
* Reading or Studying
* Collaborative Discussion
* Sustained Focus

### **Class 2: DISTRACTED BEHAVIORS**

* Phone Usage
* Side Conversations
* Looking Away
* Fidgeting / Restless Movements
* Slouching or Head Down
* Daydreaming / Blank Stare
* Off-Task Activities (doodling, unrelated tasks)
* Clock Watching

### **Class 3: DISRUPTIVE BEHAVIORS**

* Talking Out of Turn
* Getting Up / Moving Around
* Aggressive or Dramatic Gestures
* Throwing Objects
* Making Loud Noises
* Confrontational Posture
* Interrupting
* Disrespectful Gestures (eye rolling, signals)

---

## ⚙️ Stage 1 — Person Segmentation & Tracking (`adv.py`)

### **Features**

* Utilizes **YOLOv8 segmentation** for person detection.
* Optimized for **stationary classroom cameras**.
* Performs **frame-wise tracking** using smoothed bounding boxes.
* Extracts **10-second stable person clips** with uniform crop and size.
* Generates **metadata** (confidence, track IDs, frame count, crop regions).

### **Key Configurations**

| Parameter          | Description                         | Default              |
| ------------------ | ----------------------------------- | -------------------- |
| `VIDEO_PATH`       | Input classroom video               | Required             |
| `OUT_DIR`          | Output folder for clips             | `person_clips_fixed` |
| `CLIP_DURATION`    | Duration per clip (seconds)         | `10`                 |
| `MIN_CONFIDENCE`   | YOLO detection confidence threshold | `0.5`                |
| `MIN_TRACK_FRAMES` | Minimum frames for stable tracking  | `30`                 |
| `TARGET_CROP_SIZE` | Output clip resolution              | `(256, 256)`         |

---

## 🧾 Output Structure

### **1. Cropped Video Clips**

Each file follows naming convention:

```
person_0001_track_3.mp4
```

### **2. Metadata File**

`clips_metadata.json` contains:

```json
{
  "total_clips": 42,
  "created_at": "2025-10-22T18:00:00",
  "configuration": {
    "clip_duration": 10,
    "min_confidence": 0.5,
    "target_size": [256, 256],
    "min_track_frames": 30
  },
  "clips": [
    {
      "clip_id": 0,
      "filename": "person_0000_track_1.mp4",
      "track_id": 1,
      "frames_written": 250,
      "avg_confidence": 0.83,
      "crop_region": [240, 120, 560, 880]
    }
  ]
}
```

---

## 🧮 Stage 2 — Behavior Classification (MSViT)

The **Multi-Scale Vision Transformer** model takes each 10s person clip and classifies the student’s behavior into one of the three categories above.

### Example Workflow:

1. Run `adv.py` to extract clips:

   ```bash
   python adv.py
   ```
2. Feed generated clips into your **MSViT classifier**:

   ```bash
   python classify_behavior.py --input_dir person_clips_fixed --model_path msvit_best.pth
   ```
3. Output:

   ```text
   person_0003_track_1.mp4 → Class 1 (Engaged)
   person_0004_track_2.mp4 → Class 2 (Distracted)
   ```

---

## 🧰 Dependencies

Install all required libraries:

```bash
pip install ultralytics opencv-python tqdm torch numpy
```

Optional (for GPU acceleration):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

---

## 🧑‍💻 Folder Structure

```
project_root/
│
├── adv.py                        # Segmentation + tracking
├── classify_behavior.py           # (Your MSViT model)
├── input_videos/
│   └── B302_20250515125617.avi
├── person_clips_fixed/            # Output cropped clips
│   ├── person_0001_track_3.mp4
│   └── clips_metadata.json
└── models/
    └── msvit_best.pth
```

---

## 📊 Future Enhancements

* Integrate **temporal smoothing** for classification consistency.
* Add **multi-person interaction tracking**.
* Real-time classification dashboard for classroom monitoring.

DATASET LINK https://drive.google.com/drive/folders/1BZ56QMvc90QHhAVRQnKtWigh_n1nxqfl?usp=sharing


Would you like me to include an additional section explaining **how to fine-tune your MSViT model on these generated clips** (e.g., dataset folder structure, augmentation, and training command)? It would make the README production-ready.
