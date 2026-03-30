## Fine-Grained Fashion Attribute Detection in User-Generated Images

End-to-end PyTorch project for **fine-grained fashion understanding** on a subset of the **DeepFashion2** dataset, built in three stages:

- **Stage 1 - Custom CNN (Baseline)**: train a CNN from scratch for fashion category classification  
- **Stage 2 - Transfer Learning**: fine-tune EfficientNetV2, ResNet50, and DenseNet121  
- **Stage 3 - YOLOv8 Object Detection**: detect and localize fine-grained attributes (collars, sleeves, pockets, buttons, logos, patterns)  

Includes **Grad-CAM explainability**, **confusion matrix**, **ROC/PR curves**, and a **Streamlit web app**.

---

### 1. Project Structure

- **`src/`**
  - `model.py` – Custom CNN, ResNet50, DenseNet121, EfficientNetV2 builders and utilities  
  - `train.py` – training loop with cosine LR scheduler for Stage 1/2  
  - `detect.py` – YOLOv8 inference and visualization for Stage 3  
  - `gradcam.py` – Grad-CAM generation utilities  
  - `evaluate.py` – confusion matrix, ROC/PR curves, classification report  
- **`app/`**
  - `streamlit_app.py` – unified UI for classification, Grad-CAM, and YOLOv8 detection  
- **`notebooks/`**
  - `01_EDA.ipynb` – DeepFashion2 subset EDA  
  - `02_Custom_CNN.ipynb` – Stage 1 training experiments  
  - `03_Transfer_Learning.ipynb` – Stage 2 experiments (ResNet50/DenseNet121/EfficientNetV2)  
  - `04_YOLOv8_Detection.ipynb` – Stage 3 training/inference experiments  
  - `05_GradCAM.ipynb` – Grad-CAM visualizations  
- **Other**
  - `requirements.txt` – Python dependencies  

---

### 2. Setup

- **Python**: 3.10
- **Install dependencies**:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Dataset: DeepFashion2 (Subset of 5,000 Images)

Download DeepFashion2 from the official source and create a **5,000-image subset**.

For classification (Stages 1 & 2), this project expects an **ImageFolder layout**:

```text
data/deepfashion2_subset/
  train/
    tops/
    bottoms/
    dresses/
    outerwear/
    footwear/
    accessories/
  val/
    tops/
    bottoms/
    dresses/
    outerwear/
    footwear/
    accessories/
```

- You can map DeepFashion2 category IDs to your own label names (e.g. tops/bottoms/dresses).
- Only ~5,000 images are needed; feel free to sample from the original dataset.

For YOLOv8 (Stage 3), prepare labels in YOLO format:

```text
data/yolo_fashion_attributes/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml  # Ultralytics config with class names
```

`data.yaml` should contain the attribute classes:

```yaml
names: [collar, sleeve, pocket, button, logo, pattern]
```

---

### 4. Stage 1 – Custom CNN Baseline

Train a custom CNN from scratch using `src/train.py`:

```bash
python -m src.train ^
  --stage baseline ^
  --data_dir data/deepfashion2_subset ^
  --output_dir artifacts/classification ^
  --epochs 30 ^
  --batch_size 32 ^
  --lr 1e-3
```

Outputs:

- `artifacts/classification/baseline_best.pth` – best checkpoint  
- training history in the console (loss/accuracy per epoch)  

---

### 5. Stage 2 – Transfer Learning (ResNet50, DenseNet121, EfficientNetV2)

Train transfer learning models with **cosine LR scheduler** and partial freezing.

**ResNet50**:

```bash
python -m src.train ^
  --stage resnet50 ^
  --data_dir data/deepfashion2_subset ^
  --output_dir artifacts/classification ^
  --epochs 30 ^
  --batch_size 32 ^
  --lr 3e-4 ^
  --freeze_ratio 0.7
```

**DenseNet121**:

```bash
python -m src.train ^
  --stage densenet121 ^
  --data_dir data/deepfashion2_subset ^
  --output_dir artifacts/classification ^
  --epochs 30 ^
  --batch_size 32 ^
  --lr 3e-4 ^
  --freeze_ratio 0.7
```

**EfficientNetV2 (via `timm`)**:

```bash
python -m src.train ^
  --stage efficientnetv2 ^
  --data_dir data/deepfashion2_subset ^
  --output_dir artifacts/classification ^
  --epochs 30 ^
  --batch_size 32 ^
  --lr 3e-4 ^
  --freeze_ratio 0.7
```

Each run produces a `*_best.pth` checkpoint with class mapping and metadata.

---

### 6. Evaluation – Confusion Matrix, ROC, PR Curves

After training a model, evaluate it with `src/evaluate.py`:

```bash
python -m src.evaluate ^
  --checkpoint artifacts/classification/efficientnetv2_best.pth ^
  --stage efficientnetv2 ^
  --data_dir data/deepfashion2_subset ^
  --output_dir artifacts/evaluation/efficientnetv2
```

Outputs:

- `*_confusion_matrix.png` – normalized confusion matrix  
- `*_roc_curves.png` – multi-class ROC curves  
- `*_pr_curves.png` – multi-class Precision-Recall curves  
- `*_classification_report.json` – detailed metrics per class  

To build a **model comparison table** (Custom CNN vs ResNet50 vs DenseNet121 vs EfficientNetV2), run `evaluate.py` for each checkpoint and aggregate the macro/micro metrics into a single Markdown or CSV table.

---

### 7. Stage 3 – YOLOv8 Fashion Attribute Detection

Train YOLOv8 (from Ultralytics) on your attribute annotations:

```bash
yolo detect train ^
  model=yolov8s.pt ^
  data=data/yolo_fashion_attributes/data.yaml ^
  epochs=50 ^
  imgsz=640 ^
  project=artifacts/yolov8 ^
  name=fashion_attributes
```

After training, you’ll obtain weights such as:

- `artifacts/yolov8/fashion_attributes/weights/best.pt`

Run inference and save images with bounding boxes:

```bash
python -m src.detect ^
  --weights artifacts/yolov8/fashion_attributes/weights/best.pt ^
  --source data/yolo_fashion_attributes/images/val ^
  --output_dir artifacts/detections ^
  --conf_threshold 0.25
```

---

### 8. Grad-CAM Explainability

Generate Grad-CAM overlays for a single image:

```bash
python -c "from src.gradcam import generate_gradcam; \
generate_gradcam('artifacts/classification/efficientnetv2_best.pth', \
'efficientnetv2', 'path/to/image.jpg', 'artifacts/gradcam/example.jpg')"
```

This will:

- load the specified checkpoint and model architecture  
- run a forward pass, pick the top predicted class  
- compute Grad-CAM on the last conv block  
- save a heatmap overlay to `artifacts/gradcam/example.jpg`  

---

### 9. Streamlit Web App

Launch the interactive demo:

```bash
streamlit run app/streamlit_app.py
```

In the sidebar:

- select the classification model (`baseline`, `resnet50`, `densenet121`, `efficientnetv2`)  
- confirm the checkpoint path (e.g. `artifacts/classification/efficientnetv2_best.pth`)  
- set the YOLOv8 weights path (e.g. `artifacts/yolov8/fashion_attributes/weights/best.pt`)  

The app will:

- show **classification predictions** for the uploaded image  
- visualize **Grad-CAM** for explainability  
- display YOLOv8 **bounding boxes and confidence scores** for fashion attributes  

---

### 10. Notebooks

Use the notebooks for interactive exploration:

- `01_EDA.ipynb` – explore the DeepFashion2 subset, class balance, and sample images  
- `02_Custom_CNN.ipynb` – run Stage 1 experiments, visualize training/validation curves  
- `03_Transfer_Learning.ipynb` – compare ResNet50, DenseNet121, EfficientNetV2  
- `04_YOLOv8_Detection.ipynb` – experiment with training/inference configs for YOLOv8  
- `05_GradCAM.ipynb` – generate and compare Grad-CAM maps across models  

---

### 11. Notes & Tips

- The code is CPU-compatible but **GPU is strongly recommended** for training.  
- For quick experimentation, you can reduce epochs or number of images per class.  
- This repository is structured to be **GitHub-ready**: modular code, clear entry-points, and experiment-friendly notebooks.  

