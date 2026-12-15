# Scene Object Detector: a CNN from scratch for multiple object detection

**CPE461 Neural Networks, Complex Engineering Problem (Fall 2026), COMSATS University Islamabad, Wah Campus**

This project finds and classifies multiple objects in a scene with a convolutional neural network that we designed and trained ourselves. No pretrained weights are used.

## How it works

```
scene image
  → region proposals (Selective Search, or a multi-scale sliding window for comparison)
  → each proposal cropped and resized to 96×96
  → our CNN classifies it: person, car, bicycle, dog, cat, bird, bottle, chair or background
  → keep confident non-background boxes
  → non-maximum suppression per class
  → boxes + labels + confidences
```

The CNN is trained on object crops and background crops cut from **Pascal VOC 2007**. The baseline design has four conv blocks (Conv 3×3 → BatchNorm → ReLU → MaxPool, with 32, 64, 128 and 256 filters), then global average pooling, Dense 256, Dropout 0.5 and a 9-way softmax. Notebook 03 justifies or changes each of these choices by controlled experiments.

## Repository layout

| File | What it does |
|---|---|
| `cnn_utils.py` | Shared code: settings, VOC parsing, crop extraction, `build_model(cfg)`, proposals, detection, NMS, mAP, plots |
| `notebooks/01_data_prep.ipynb` | Downloads VOC 2007, extracts and balances 96×96 crops, makes the train/val/test splits |
| `notebooks/02_train.ipynb` | Builds and trains the CNN with early stopping; saves the model and the learning history |
| `notebooks/03_experiments.ipynb` | Architecture comparison: depth, filters, kernel, head, dropout, BatchNorm, augmentation, input size, optimizer |
| `notebooks/04_evaluate.ipynb` | Test metrics, confusion matrix, mistakes, learned filters, feature maps, Grad-CAM |
| `notebooks/05_detect.ipynb` | Full detector: threshold tuning, mAP@0.5 on VOC test, Selective Search vs sliding window, our own photos |
| `notebooks/06_app.ipynb` | Gradio dashboard for the demo: upload or webcam, detections, model performance page |
| `notebooks/07_improve.ipynb` | Improvement rounds: more data, deeper and wider CNNs, hard-example mining; picks the final model by detection mAP |
| `notebooks/08_random_scenes.ipynb` | Tests the detector on 300 cluttered MS-COCO photos it has never seen, plus your own photos |
| `notebooks/09_box_regression.ipynb` | Trains a second CNN of our own that moves and resizes proposals to fit objects (R-CNN box regression), and measures its effect on mAP |

## Running it on Google Colab

1. Open the notebooks in Colab (File › Open notebook › GitHub, or upload them). Set **Runtime › Change runtime type › T4 GPU**.
2. Run the notebooks in order: **01 → 02** (baseline) **→ 07** (improvement rounds, picks the final model) **→ 09** (box regression) **→ 04 → 05 → 08 → 06**. Notebook 03 is the one-setting-at-a-time ablation study for the report and can run any time after 01.
3. For the demo, put your own photos in `MyDrive/NN_CEP/my_scenes/` before running 05 and 06.

Each notebook connects Google Drive and writes its own copy of `cnn_utils.py` into `MyDrive/NN_CEP/`, so there is nothing to upload by hand. To change the shared code, edit `cnn_utils.py` here and rebuild the notebooks; an edit made only in Drive is overwritten the next time a notebook runs.

All data, models, figures and metrics are saved under `MyDrive/NN_CEP/`, so a Colab disconnect loses nothing. Notebook 03 resumes where it stopped.

| Notebook | Approximate time on a T4 |
|---|---|
| 01 data prep | 10–20 min (mostly the download) |
| 02 training | 5–15 min |
| 03 experiments | 1.5–3 h (can be split over sessions) |
| 04 evaluation | 2–3 min |
| 05 detection | 30–45 min with 500 test images |
| 06 dashboard | runs until stopped |

If the VOC download links fail, download `VOCtrainval_06-Nov-2007.tar` and `VOCtest_06-Nov-2007.tar` yourself and put them in `MyDrive/NN_CEP/data/voc_tars/`.

## Outputs used in the report

`results/figures/`: `class_counts.png`, `sample_crops.png`, `learning_curves.png`, `experiments.png`, `confusion_matrix.png`, `mistakes.png`, `conv1_filters.png`, `feature_maps.png`, `grad_cam.png`, `pipeline_steps.png`, `pr_curves.png`
`results/`: `metrics.json`, `experiments.csv`, `history.json`, `final_config.json`, `detect_settings.json`, `detections/`

## Dataset

M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn and A. Zisserman, *The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results*. http://host.robots.ox.ac.uk/pascal/VOC/voc2007/

## Planning documents

- Project plan: https://claude.ai/artifact/V5LnsShNEFPzNJD3xatbTY
- Dashboard design: https://claude.ai/artifact/AqsuombyHXaacdKJuxsL14
