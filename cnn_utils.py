"""
cnn_utils.py - shared code for the CPE461 CEP:
"Convolutional Neural Network Model for Multiple Object Detection in a Scene".

Every notebook (01 to 06) imports this file from Google Drive, so the data
settings, the model builder and the detection pipeline are defined in one place.

Pipeline (R-CNN style, everything trained from scratch, no pretrained weights):
    scene image
      -> region proposals (Selective Search, or a multi-scale sliding window)
      -> each proposal cropped and resized to CROP_SIZE x CROP_SIZE
      -> our own CNN classifies it as one of CLASSES (the last one is "background")
      -> keep confident non-background boxes
      -> non-maximum suppression (NMS) per class
      -> final boxes + labels + confidences
"""

import json
import os
import random
import time
import xml.etree.ElementTree as ET

import numpy as np

# ---------------------------------------------------------------------------
# 1. Project settings
# ---------------------------------------------------------------------------

# Eight visually diverse Pascal VOC classes + background (always last).
OBJECT_CLASSES = ["person", "car", "bicycle", "dog", "cat", "bird", "bottle", "chair"]
CLASSES = OBJECT_CLASSES + ["background"]
NUM_CLASSES = len(CLASSES)
BG_ID = NUM_CLASSES - 1
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Crops are stored at this size. The model resizes them to cfg["input_size"]
# itself, so the input-size experiment needs no new dataset.
CROP_SIZE = 96

# One colour per class for drawing boxes (RGB).
CLASS_COLORS = {
    "person": (29, 78, 216), "car": (194, 65, 12), "bicycle": (190, 24, 93),
    "dog": (4, 120, 87), "cat": (180, 83, 9), "bird": (14, 116, 144),
    "bottle": (126, 34, 206), "chair": (71, 85, 105),
}

SEED = 42


def set_seed(seed=SEED):
    """Make runs repeatable (same data order and same initial weights)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_paths(root):
    """All the folders the notebooks use, under one Drive folder."""
    paths = {
        "root": root,
        "data": os.path.join(root, "data"),
        "models": os.path.join(root, "models"),
        "results": os.path.join(root, "results"),
        "figures": os.path.join(root, "results", "figures"),
        "my_scenes": os.path.join(root, "my_scenes"),
        "detections": os.path.join(root, "results", "detections"),
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    paths["crops"] = os.path.join(paths["data"], "crops_%d.npz" % CROP_SIZE)
    paths["splits"] = os.path.join(paths["data"], "image_splits.json")
    paths["model"] = os.path.join(paths["models"], "final_cnn.keras")
    paths["history"] = os.path.join(paths["results"], "history.json")
    paths["metrics"] = os.path.join(paths["results"], "metrics.json")
    paths["experiments"] = os.path.join(paths["results"], "experiments.csv")
    paths["final_cfg"] = os.path.join(paths["results"], "final_config.json")
    paths["regressor"] = os.path.join(paths["models"], "box_regressor.keras")
    return paths


# ---------------------------------------------------------------------------
# 2. Boxes: IoU and non-maximum suppression
#    A box is (x1, y1, x2, y2) in pixels, x2/y2 exclusive.
# ---------------------------------------------------------------------------

def iou(a, b):
    """Intersection over Union of two boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_many(box, boxes):
    """IoU of one box against an (N, 4) array of boxes."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def nms(boxes, scores, iou_threshold=0.3):
    """Greedy non-maximum suppression. Returns the indices of boxes to keep.

    Take the highest-scoring box, delete every remaining box that overlaps it by
    more than iou_threshold, and repeat with what is left.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores))
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        overlaps = iou_many(boxes[i], boxes[order[1:]])
        order = order[1:][overlaps <= iou_threshold]
    return keep


# ---------------------------------------------------------------------------
# 3. Pascal VOC: annotations and training crops
# ---------------------------------------------------------------------------

def parse_voc_xml(xml_path):
    """Read one VOC annotation file -> list of dicts (name, box, difficult)."""
    root = ET.parse(xml_path).getroot()
    objects = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        # VOC boxes are 1-based and inclusive; convert to 0-based, x2/y2 exclusive.
        box = (int(float(bb.find("xmin").text)) - 1, int(float(bb.find("ymin").text)) - 1,
               int(float(bb.find("xmax").text)), int(float(bb.find("ymax").text)))
        diff = obj.find("difficult")
        objects.append({
            "name": obj.find("name").text.strip(),
            "box": box,
            "difficult": int(diff.text) if diff is not None else 0,
        })
    return objects


def read_image_ids(voc_dir, split):
    """Image ids listed in ImageSets/Main/<split>.txt (train, val, trainval, test)."""
    with open(os.path.join(voc_dir, "ImageSets", "Main", split + ".txt")) as f:
        return [line.strip() for line in f if line.strip()]


def load_image_rgb(path):
    """Load an image file as an RGB uint8 array."""
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_resize(img, box, size=CROP_SIZE):
    """Cut a box out of an image and resize it to size x size."""
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def crop_ctx(img, box, context=1.0, size=CROP_SIZE):
    """Crop a box with some of its surroundings: the crop is `context` times the box's
    width and height, centred on it (parts outside the image are filled with black).
    context 1.0 is exactly crop_resize, the crop the earlier models were trained on."""
    if not context or context == 1.0:
        return crop_resize(img, box, size)
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * context, (y2 - y1) * context
    X1, Y1, X2, Y2 = [int(round(v)) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)]
    pad = max(0, -X1, -Y1, X2 - w, Y2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        X1, Y1, X2, Y2 = X1 + pad, Y1 + pad, X2 + pad, Y2 + pad
    return cv2.resize(img[Y1:Y2, X1:X2], (size, size), interpolation=cv2.INTER_AREA)


def jitter_box(box, img_w, img_h, rng, max_shift=0.15):
    """A slightly shifted/scaled copy of a box, like an imprecise proposal."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy = rng.uniform(-max_shift, max_shift, 2) * (bw, bh)
    sw, sh = rng.uniform(1 - max_shift, 1 + max_shift, 2)
    cx, cy = x1 + bw / 2 + dx, y1 + bh / 2 + dy
    nw, nh = bw * sw, bh * sh
    return (max(0, cx - nw / 2), max(0, cy - nh / 2),
            min(img_w, cx + nw / 2), min(img_h, cy + nh / 2))


def random_background_boxes(gt_boxes, img_w, img_h, rng, n=3, max_iou=0.3,
                            min_size=24, tries=60):
    """Random boxes that overlap no object by more than max_iou.

    They teach the CNN what "not an object" looks like, which is what most
    region proposals are.
    """
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        side = rng.uniform(0.1, 0.6) * min(img_w, img_h)
        aspect = rng.choice([0.5, 0.75, 1.0, 1.5, 2.0])
        bw, bh = side * np.sqrt(aspect), side / np.sqrt(aspect)
        if bw < min_size or bh < min_size or bw >= img_w or bh >= img_h:
            continue
        x1, y1 = rng.uniform(0, img_w - bw), rng.uniform(0, img_h - bh)
        box = (x1, y1, x1 + bw, y1 + bh)
        if len(gt_boxes) == 0 or iou_many(box, gt_boxes).max() <= max_iou:
            out.append(box)
    return out


def extract_crops(voc_dir, image_ids, rng, min_obj_size=20, jitter_copies=1,
                  bg_per_image=3, log_every=500):
    """Build the classification dataset from VOC images.

    For every image:
      - each non-difficult object of our classes -> one exact crop
        + `jitter_copies` slightly shifted crops (labelled as the object)
      - `bg_per_image` random background crops
    Objects of other VOC classes are not used as positives, but background
    crops are kept away from them too, so they are never labelled background.

    Returns X (N, CROP_SIZE, CROP_SIZE, 3) uint8, y (N,) int, src (N,) image index.
    """
    X, y, src = [], [], []
    t0 = time.time()
    for k, img_id in enumerate(image_ids):
        objs = parse_voc_xml(os.path.join(voc_dir, "Annotations", img_id + ".xml"))
        img = load_image_rgb(os.path.join(voc_dir, "JPEGImages", img_id + ".jpg"))
        h, w = img.shape[:2]
        all_boxes = np.array([o["box"] for o in objs], dtype=np.float32).reshape(-1, 4)
        for o in objs:
            if o["name"] not in CLASS_TO_ID or o["difficult"]:
                continue
            x1, y1, x2, y2 = o["box"]
            if min(x2 - x1, y2 - y1) < min_obj_size:
                continue
            boxes = [o["box"]] + [jitter_box(o["box"], w, h, rng) for _ in range(jitter_copies)]
            for b in boxes:
                c = crop_resize(img, b)
                if c is not None:
                    X.append(c); y.append(CLASS_TO_ID[o["name"]]); src.append(k)
        for b in random_background_boxes(all_boxes, w, h, rng, n=bg_per_image):
            c = crop_resize(img, b)
            if c is not None:
                X.append(c); y.append(BG_ID); src.append(k)
        if log_every and (k + 1) % log_every == 0:
            print("  %d/%d images, %d crops, %.0f s" % (k + 1, len(image_ids), len(X), time.time() - t0))
    X = np.stack(X).astype(np.uint8) if X else np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    return X, np.array(y, dtype=np.int64), np.array(src, dtype=np.int64)


def balance(X, y, cap_per_class, rng):
    """Keep at most cap_per_class[c] random samples of each class c."""
    keep = []
    for c in range(NUM_CLASSES):
        idx = np.where(y == c)[0]
        cap = cap_per_class.get(c, len(idx)) if isinstance(cap_per_class, dict) else cap_per_class
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.extend(idx.tolist())
    keep = np.array(sorted(keep))
    return X[keep], y[keep]


def class_counts(y):
    return {CLASSES[c]: int((y == c).sum()) for c in range(NUM_CLASSES)}


def load_crops(path):
    d = np.load(path)
    return (d["X_train"], d["y_train"]), (d["X_val"], d["y_val"]), (d["X_test"], d["y_test"])


# ---------------------------------------------------------------------------
# 4. The CNN, built from a settings dictionary (as in the guide, Chapter 7)
# ---------------------------------------------------------------------------

BASELINE_CFG = {
    "name": "baseline",
    "input_size": 64,              # crops are resized to this inside the model
    "filters": [32, 64, 128, 256],  # one conv block per entry
    "kernel": 3,
    "convs_per_block": 1,
    "batchnorm": True,
    "activation": "relu",
    "pool": "max",                 # max | avg | none
    "head": "gap",                 # gap (global average pooling) | flatten
    "dense": 256,                  # 0 = no hidden dense layer
    "dropout": 0.5,
    "augment": True,
    "optimizer": "adam",
    "lr": 1e-3,
    "batch_size": 64,
    "label_smoothing": 0.0,        # >0 softens the targets so the CNN is less over-confident
    "residual": False,             # True: each block adds its input back (a 1x1 conv matches the width)
}


def build_model(cfg=None):
    """Build (not compile) our CNN from a settings dict. No pretrained weights."""
    from tensorflow import keras
    from tensorflow.keras import layers

    cfg = {**BASELINE_CFG, **(cfg or {})}
    s = cfg["input_size"]
    inputs = keras.Input(shape=(CROP_SIZE, CROP_SIZE, 3), name="crop_uint8")
    x = layers.Resizing(s, s, name="resize")(inputs)
    x = layers.Rescaling(1.0 / 255, name="scale_0_1")(x)
    if cfg["augment"]:  # only active during training
        x = layers.RandomFlip("horizontal", name="aug_flip")(x)
        x = layers.RandomTranslation(0.1, 0.1, name="aug_shift")(x)
        x = layers.RandomRotation(0.05, name="aug_rotate")(x)
        x = layers.RandomContrast(0.2, name="aug_contrast")(x)

    for b, f in enumerate(cfg["filters"], start=1):
        block_in = x
        for k in range(cfg["convs_per_block"]):
            name = "conv%d" % b if cfg["convs_per_block"] == 1 else "conv%d_%d" % (b, k + 1)
            last = k == cfg["convs_per_block"] - 1
            x = layers.Conv2D(f, cfg["kernel"], padding="same",
                              use_bias=not cfg["batchnorm"], name=name)(x)
            if cfg["batchnorm"]:
                x = layers.BatchNormalization(name=name + "_bn")(x)
            if cfg.get("residual") and last:      # ResNet-style: add the block's input before the last activation
                short = block_in
                if block_in.shape[-1] != f:
                    short = layers.Conv2D(f, 1, padding="same", use_bias=False, name="skip%d" % b)(block_in)
                    short = layers.BatchNormalization(name="skip%d_bn" % b)(short)
                x = layers.Add(name="add%d" % b)([x, short])
            x = layers.Activation(cfg["activation"], name=name + "_" + cfg["activation"])(x)
        if cfg["pool"] == "max":
            x = layers.MaxPooling2D(2, name="pool%d" % b)(x)
        elif cfg["pool"] == "avg":
            x = layers.AveragePooling2D(2, name="pool%d" % b)(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x) if cfg["head"] == "gap" \
        else layers.Flatten(name="flatten")(x)
    if cfg["dense"]:
        x = layers.Dense(cfg["dense"], activation=cfg["activation"], name="dense1")(x)
    if cfg["dropout"]:
        x = layers.Dropout(cfg["dropout"], name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32", name="softmax")(x)
    return keras.Model(inputs, outputs, name=cfg["name"])


def load_model_compat(path, compile=False):
    """Load a .keras file, also one saved by a newer Keras.
    Another Keras version can write settings this one does not know (for example
    'input_axes' on GlorotUniform, or 'renorm' on BatchNormalization). Each
    setting the error names is removed from the saved config, and loading is
    tried again. Only settings are removed: the weights are not touched."""
    import json as _json, os as _os, re as _re, tempfile, zipfile
    import tensorflow as tf
    try:
        return tf.keras.models.load_model(path, compile=compile)
    except (TypeError, ValueError) as e:
        err = str(e)
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    cfg = _json.loads(files["config.json"])
    dropped = set()

    def strip(o, key):
        if isinstance(o, dict):
            o.pop(key, None)
            for v in o.values():
                strip(v, key)
        elif isinstance(o, list):
            for v in o:
                strip(v, key)

    def unknown_keys(msg):
        keys = _re.findall(r"unexpected keyword argument '(\w+)'", msg)
        for group in _re.findall(r"Unrecognized keyword arguments[^{]*\{([^}]*)\}", msg):
            keys += _re.findall(r"'(\w+)'\s*:", group)
        return [k for k in keys if k not in dropped]

    for _ in range(50):
        keys = unknown_keys(err)
        if not keys:
            raise RuntimeError("Could not load " + path + ": " + err[-500:])
        for k in keys:
            dropped.add(k)
            strip(cfg, k)
        files["config.json"] = _json.dumps(cfg).encode()
        tmp = _os.path.join(tempfile.mkdtemp(), "compat.keras")
        with zipfile.ZipFile(tmp, "w") as z:
            for n, b in files.items():
                z.writestr(n, b)
        try:
            model = tf.keras.models.load_model(tmp, compile=compile)
            print("Loaded", path, "after removing newer-Keras settings:", sorted(dropped))
            return model
        except (TypeError, ValueError) as e:
            err = str(e)
    raise RuntimeError("Could not load " + path + ": " + err[-500:])


def load_cnn(path):
    """Load a saved model. Models trained with mixed precision on a GPU are
    rebuilt in float32 when there is no GPU, because float16 maths is very slow on CPU."""
    import json as _json
    import tensorflow as tf
    model = load_model_compat(path, compile=True)
    if tf.config.list_physical_devices("GPU"):
        return model
    cfg = _json.dumps(model.get_config())
    if "mixed_float16" not in cfg:
        return model
    tf.keras.mixed_precision.set_global_policy("float32")
    clean = model.__class__.from_config(_json.loads(cfg.replace("mixed_float16", "float32")))
    clean.set_weights(model.get_weights())
    return clean


def make_optimizer(name, lr):
    from tensorflow import keras
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr)
    if name == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=lr)
    return keras.optimizers.Adam(learning_rate=lr)


def compile_model(model, cfg=None):
    cfg = {**BASELINE_CFG, **(cfg or {})}
    from tensorflow import keras
    loss = "sparse_categorical_crossentropy"
    if cfg.get("label_smoothing"):
        try:
            loss = keras.losses.SparseCategoricalCrossentropy(label_smoothing=cfg["label_smoothing"])
        except TypeError:      # older Keras: no label smoothing for integer labels
            print("This Keras version has no label smoothing for integer labels; training without it.")
    model.compile(optimizer=make_optimizer(cfg["optimizer"], cfg["lr"]), loss=loss, metrics=["accuracy"])
    return model


def class_weights(y):
    """Weights inversely proportional to class frequency (helps rare classes)."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    w = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(NUM_CLASSES)}


def last_conv_layer_name(model):
    """Name of the last conv activation (used by Grad-CAM)."""
    from tensorflow.keras import layers
    name = None
    for layer in model.layers:
        if isinstance(layer, layers.Activation) and layer.name.startswith("conv"):
            name = layer.name
    return name


# ---------------------------------------------------------------------------
# 5. Region proposals
# ---------------------------------------------------------------------------

def selective_search(img_rgb, mode="fast", max_side=500, max_proposals=2000, min_size=20):
    """Selective Search (classical, no learning) -> (N, 4) boxes x1, y1, x2, y2.

    The image is shrunk so its longer side is max_side for speed, and the boxes
    are scaled back to the original size.
    """
    import cv2
    h, w = img_rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img_rgb, (int(w * scale), int(h * scale))) if scale < 1 else img_rgb
    cv2.setNumThreads(max(1, os.cpu_count() or 1))
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if mode == "quality":
        ss.switchToSelectiveSearchQuality()
    else:
        ss.switchToSelectiveSearchFast()
    rects = ss.process()
    boxes = []
    for (x, y, bw, bh) in rects:
        x1, y1, x2, y2 = x / scale, y / scale, (x + bw) / scale, (y + bh) / scale
        if x2 - x1 >= min_size and y2 - y1 >= min_size:
            boxes.append((x1, y1, x2, y2))
        if len(boxes) >= max_proposals:
            break
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def sliding_window(img_rgb, fractions=(0.15, 0.25, 0.4, 0.6, 0.85),
                   aspects=(0.5, 1.0, 2.0), stride_frac=0.33, max_proposals=4000):
    """Multi-scale sliding window: square-ish windows of several sizes and
    shapes slid over the whole image. Fully hand-made; slower and less precise
    than Selective Search, used as the comparison method."""
    h, w = img_rgb.shape[:2]
    short = min(h, w)
    boxes = []
    for f in fractions:
        for a in aspects:
            bw, bh = f * short * np.sqrt(a), f * short / np.sqrt(a)
            if bw > w or bh > h:
                continue
            sx, sy = max(4, bw * stride_frac), max(4, bh * stride_frac)
            for y1 in np.arange(0, h - bh + 1, sy):
                for x1 in np.arange(0, w - bw + 1, sx):
                    boxes.append((x1, y1, x1 + bw, y1 + bh))
    boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) > max_proposals:
        idx = np.random.default_rng(0).choice(len(boxes), max_proposals, replace=False)
        boxes = boxes[np.sort(idx)]
    return boxes


# ---------------------------------------------------------------------------
# 6. Detection = proposals + CNN + threshold + NMS
# ---------------------------------------------------------------------------

DETECT_DEFAULTS = {
    "method": "selective_search",   # or "sliding_window"
    "conf_threshold": 0.6,
    "nms_iou": 0.3,
    "max_proposals": 2000,
    "batch_size": 256,
    "agnostic_iou": 0.5,            # one label per object: drop a box that overlaps a
                                    # higher-scoring box of ANY class by more than this (None = off)
    "contain_frac": 0.85,           # drop boxes on parts of a bigger box of the same kind (None = off)
    "cross_contain": None,          # drop a box lying mostly inside a higher-scoring box of ANY class (None = off)
    "temperature": 1.0,             # score calibration: softmax(log p / T); T > 1 spreads over-confident scores
    "tta": False,                   # also score the mirrored crop and average the two
    "context": 1.0,                 # crop this many times the box size (must match how the CNN was trained)
}


def propose(img_rgb, method="selective_search", max_proposals=2000):
    """Candidate boxes from the chosen proposal method."""
    if method == "sliding_window":
        return sliding_window(img_rgb, max_proposals=max_proposals)
    return selective_search(img_rgb, max_proposals=max_proposals)


def calibrate(probs, temperature=1.0):
    """Temperature scaling: softmax(log(p) / T). T > 1 makes the scores less extreme
    without changing which class wins (fitted on validation proposals, notebook 13)."""
    if not temperature or temperature == 1.0 or len(probs) == 0:
        return probs
    z = np.log(np.clip(probs, 1e-12, 1.0)) / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def classify_proposals(model, img_rgb, props, batch_size=256, regressor=None, refine_min=0.05, tta=False,
                       context=1.0):
    """Crop every proposal, resize it, and let the CNN score it.

    If a box regressor is given, proposals that look like an object (best object
    probability >= refine_min) are moved and resized by it (see refine_boxes).
    Returns (kept proposals, class probabilities (N, NUM_CLASSES))."""
    if len(props) == 0:
        return props, np.zeros((0, NUM_CLASSES), np.float32)
    crops = [crop_ctx(img_rgb, b, context) for b in props]
    ok = [i for i, c in enumerate(crops) if c is not None]
    if not ok:
        return props[:0], np.zeros((0, NUM_CLASSES), np.float32)
    batch = np.stack([crops[i] for i in ok])
    probs = model.predict(batch, batch_size=batch_size, verbose=0)
    if tta:   # the mirrored crop must agree too: averaging removes many one-off false scores
        probs = 0.5 * (probs + model.predict(batch[:, :, ::-1], batch_size=batch_size, verbose=0))
    props = np.asarray(props, np.float32)[ok]
    if regressor is not None:
        props = refine_scored(regressor, img_rgb, props, probs, refine_min, batch_size)
    return props, probs


def refine_scored(regressor, img_rgb, props, probs, refine_min=0.05, batch_size=256):
    """Box-regress only the proposals that look like an object; leave the rest."""
    props = np.asarray(props, np.float32).copy()
    sel = np.where(probs[:, :BG_ID].max(axis=1) >= refine_min)[0]
    if len(sel):
        props[sel] = refine_boxes(regressor, img_rgb, props[sel], batch_size)
    return props


ANIMALS = {"dog", "cat", "bird"}


def suppress_parts(dets, contain_frac=0.85, any_class=False):
    """Drop a box that lies mostly (contain_frac of its area) inside a higher-scoring
    box of the same class, or of another animal class. This removes boxes on parts
    of an object (a dog's head boxed again as "dog" or "cat") but keeps, for example,
    a bottle held by a person."""
    kept = []
    for d in dets:                                   # dets are sorted by score
        x1, y1, x2, y2 = d["box"]
        area = max(1e-9, (x2 - x1) * (y2 - y1))
        part = False
        for k in kept:
            same = any_class or k["label"] == d["label"] or (k["label"] in ANIMALS and d["label"] in ANIMALS)
            if not same:
                continue
            a1, b1, a2, b2 = k["box"]
            inter = max(0.0, min(x2, a2) - max(x1, a1)) * max(0.0, min(y2, b2) - max(y1, b1))
            if inter / area >= contain_frac:
                part = True
                break
        if not part:
            kept.append(d)
    return kept


def postprocess(props, probs, conf_threshold=0.6, nms_iou=0.3, per_class=True, agnostic_iou=None,
                contain_frac=None, cross_contain=None):
    """Turn scored proposals into detections, then per-class NMS.

    per_class=True: a proposal is a candidate for every object class whose own
    probability reaches the threshold (it may also win for background). This finds
    more objects at low thresholds. per_class=False: only the top class counts.

    agnostic_iou: after the per-class NMS, a second NMS over all classes together,
    so one object keeps only its best label (no "dog" and "cat" on the same head).
    contain_frac: also drop part-of-object boxes (see suppress_parts).
    cross_contain: drop a box lying mostly inside a higher-scoring box of any class
    (a "bird" on a car's mirror, a "bottle" on a bird's body).
    """
    dets = []
    if len(props) == 0:
        return dets
    if per_class:
        for c in range(BG_ID):
            idx = np.where(probs[:, c] >= conf_threshold)[0]
            for k in nms(props[idx], probs[idx, c], nms_iou):
                i = idx[k]
                dets.append({"label": CLASSES[c], "score": float(probs[i, c]),
                             "box": [float(v) for v in props[i]]})
    else:
        labels = probs.argmax(axis=1)
        scores = probs.max(axis=1)
        mask = (labels != BG_ID) & (scores >= conf_threshold)
        for c in np.unique(labels[mask]):
            idx = np.where(mask & (labels == c))[0]
            for k in nms(props[idx], scores[idx], nms_iou):
                i = idx[k]
                dets.append({"label": CLASSES[int(c)], "score": float(scores[i]),
                             "box": [float(v) for v in props[i]]})
    dets.sort(key=lambda d: -d["score"])
    if agnostic_iou and len(dets) > 1:
        keep = nms(np.array([d["box"] for d in dets], np.float32),
                   np.array([d["score"] for d in dets]), agnostic_iou)
        dets = [dets[k] for k in sorted(keep)]
    if contain_frac:
        dets = suppress_parts(dets, contain_frac)
    if cross_contain:
        dets = suppress_parts(dets, cross_contain, any_class=True)
    return dets


def detect(model, img_rgb, settings=None, regressor=None):
    """Run the full detector on one RGB image.

    Returns (detections, info):
      detections: list of {"label", "score", "box"} sorted by score
      info: proposal boxes and per-stage timings in ms
    """
    s = {**DETECT_DEFAULTS, **(settings or {})}
    t0 = time.time()
    props = propose(img_rgb, s["method"], s["max_proposals"])
    t1 = time.time()
    props, probs = classify_proposals(model, img_rgb, props, s["batch_size"], regressor, tta=s.get("tta", False),
                                      context=s.get("context", 1.0))
    probs = calibrate(probs, s.get("temperature", 1.0))
    t2 = time.time()
    dets = postprocess(props, probs, s["conf_threshold"], s["nms_iou"], agnostic_iou=s.get("agnostic_iou"),
                       contain_frac=s.get("contain_frac"), cross_contain=s.get("cross_contain"))
    t3 = time.time()
    info = {"proposals": props, "n_proposals": int(len(props)),
            "ms_proposals": 1000 * (t1 - t0), "ms_cnn": 1000 * (t2 - t1),
            "ms_nms": 1000 * (t3 - t2), "ms_total": 1000 * (t3 - t0)}
    return dets, info


def draw_detections(img_rgb, dets, proposals=None, thickness=None):
    """Return a copy of the image with labelled boxes drawn on it."""
    import cv2
    out = img_rgb.copy()
    h, w = out.shape[:2]
    t = thickness or max(2, int(round(max(h, w) / 300)))
    if proposals is not None:
        for b in proposals[:300]:
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(out, (x1, y1), (x2, y2), (200, 200, 200), 1)
    fs = max(0.5, max(h, w) / 1100)
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        col = CLASS_COLORS.get(d["label"], (255, 0, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, t)
        text = "%s %.2f" % (d["label"], d["score"])
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t - 1))
        ty = max(th + base + 2, y1)
        cv2.rectangle(out, (x1, ty - th - base - 4), (x1 + tw + 6, ty), col, -1)
        cv2.putText(out, text, (x1 + 3, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 7. Detection evaluation: VOC-style average precision and mAP
# ---------------------------------------------------------------------------

def average_precision(recall, precision):
    """Area under the precision-recall curve (VOC 2010+ all-point method)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_map(all_dets, all_gts, iou_threshold=0.5):
    """mAP over images.

    all_dets: {image_id: [{"label", "score", "box"}, ...]}
    all_gts:  {image_id: [{"name", "box", "difficult"}, ...]}
    Difficult ground-truth objects are ignored (neither hit nor miss), as in VOC.
    Returns {"mAP", "AP": {class: ap}, "pr": {class: (recall, precision)}}.
    """
    result = {"AP": {}, "pr": {}, "tp": 0, "fp": 0, "npos": 0}
    for cname in OBJECT_CLASSES:
        gts, npos = {}, 0
        for img_id, objs in all_gts.items():
            boxes = [o["box"] for o in objs if o["name"] == cname]
            diff = [o["difficult"] for o in objs if o["name"] == cname]
            gts[img_id] = {"boxes": np.array(boxes, np.float32).reshape(-1, 4),
                           "difficult": np.array(diff, bool),
                           "used": np.zeros(len(boxes), bool)}
            npos += int((~np.array(diff, bool)).sum()) if diff else 0
        dets = [(img_id, d["score"], d["box"]) for img_id, ds in all_dets.items()
                for d in ds if d["label"] == cname]
        dets.sort(key=lambda t: -t[1])
        tp, fp = np.zeros(len(dets)), np.zeros(len(dets))
        for i, (img_id, _, box) in enumerate(dets):
            g = gts.get(img_id)
            if g is None or len(g["boxes"]) == 0:
                fp[i] = 1
                continue
            ious = iou_many(box, g["boxes"])
            j = int(ious.argmax())
            if ious[j] >= iou_threshold:
                if g["difficult"][j]:
                    continue
                if not g["used"][j]:
                    tp[i] = 1
                    g["used"][j] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        result["tp"] += int(tp.sum()); result["fp"] += int(fp.sum()); result["npos"] += npos
        if npos == 0:
            continue
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        rec = tp_c / npos
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        result["AP"][cname] = average_precision(rec, prec)
        result["pr"][cname] = (rec, prec)
    result["mAP"] = float(np.mean(list(result["AP"].values()))) if result["AP"] else 0.0
    p = result["tp"] / max(result["tp"] + result["fp"], 1)
    r = result["tp"] / max(result["npos"], 1)
    result["precision"], result["recall"] = p, r
    result["f1"] = 2 * p * r / max(p + r, 1e-9)
    return result


# ---------------------------------------------------------------------------
# 8. Getting VOC onto the Colab disk, training helper, proposal mining
# ---------------------------------------------------------------------------

VOC_URLS = {
    "VOCtrainval_06-Nov-2007.tar": [
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
        "https://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
    ],
    "VOCtest_06-Nov-2007.tar": [
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
        "https://pjreddie.com/media/files/VOCtest_06-Nov-2007.tar",
    ],
}


VOC2012_URLS = {
    "VOCtrainval_11-May-2012.tar": [
        "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
        "https://pjreddie.com/media/files/VOCtrainval_11-May-2012.tar",
    ],
}


def prepare_voc2012(local_dir, tar_dir):
    """Make sure VOC 2012 trainval (11,540 images) is unpacked under local_dir.
    Returns the VOC2012 folder."""
    import tarfile
    import urllib.request
    voc_dir = os.path.join(local_dir, "VOCdevkit", "VOC2012")
    if os.path.exists(os.path.join(voc_dir, "ImageSets", "Main", "trainval.txt")):
        return voc_dir
    os.makedirs(tar_dir, exist_ok=True)
    for name, urls in VOC2012_URLS.items():
        dest = os.path.join(tar_dir, name)
        if not (os.path.exists(dest) and os.path.getsize(dest) > 1e9):
            for url in urls:
                try:
                    print("Downloading", url)
                    urllib.request.urlretrieve(url, dest + ".part")
                    os.replace(dest + ".part", dest)
                    break
                except Exception as e:
                    print("  failed:", e)
            else:
                raise RuntimeError("Could not download " + name)
        print("Unpacking", name)
        with tarfile.open(dest) as tar:
            tar.extractall(local_dir)
    return voc_dir


def prepare_voc(local_dir, tar_dir):
    """Make sure VOC 2007 is unpacked under local_dir. Uses the copies kept in
    Drive (tar_dir) and downloads only what is missing. Returns the VOC2007 folder."""
    import tarfile
    import urllib.request
    voc_dir = os.path.join(local_dir, "VOCdevkit", "VOC2007")
    if os.path.exists(os.path.join(voc_dir, "ImageSets", "Main", "test.txt")):
        return voc_dir
    os.makedirs(tar_dir, exist_ok=True)
    for name, urls in VOC_URLS.items():
        dest = os.path.join(tar_dir, name)
        if not (os.path.exists(dest) and os.path.getsize(dest) > 100e6):
            for url in urls:
                try:
                    print("Downloading", url)
                    urllib.request.urlretrieve(url, dest + ".part")
                    os.replace(dest + ".part", dest)
                    break
                except Exception as e:
                    print("  failed:", e)
            else:
                raise RuntimeError("Could not download " + name)
        print("Unpacking", name)
        with tarfile.open(dest) as tar:
            tar.extractall(local_dir)
    return voc_dir


def train(cfg, X_train, y_train, X_val, y_val, epochs=60, patience=10,
          checkpoint_path=None, verbose=2, strategy=None, init_model=None):
    """Build, compile and train one design. Returns (model, history dict, minutes).
    strategy: a tf.distribute strategy (e.g. MirroredStrategy for Kaggle's two GPUs).
    init_model: path of a saved model to start from (fine-tuning) instead of random
    weights; its own layers are kept and cfg only sets the training settings."""
    import contextlib
    import tensorflow as tf
    set_seed()
    tf.keras.backend.clear_session()
    with (strategy.scope() if strategy is not None else contextlib.nullcontext()):
        if init_model:
            model = compile_model(load_model_compat(init_model), cfg)
        else:
            model = compile_model(build_model(cfg), cfg)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=max(2, patience // 2 - 1), min_lr=1e-5, verbose=1),
    ]
    if checkpoint_path:
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_loss", save_best_only=True, verbose=0))
    t0 = time.time()
    h = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                  batch_size=cfg.get("batch_size", 64), class_weight=class_weights(y_train),
                  callbacks=callbacks, verbose=verbose)
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    return model, hist, (time.time() - t0) / 60


def mine_proposals(model, voc_dir, image_ids, rng, max_props=1000, pos_iou=0.6, neg_iou=0.3,
                   pos_per_object=3, hard_neg_per_image=8, hard_score=0.3, log_every=100):
    """Hard-example mining with Selective Search, as in R-CNN.

    For each image, Selective Search proposals are compared with the ground truth:
      - proposals with IoU >= pos_iou to an object of our classes become extra
        positive crops of that class (they look exactly like what the detector sees)
      - proposals with IoU < neg_iou to every object that the current model
        still calls an object with score >= hard_score become "hard" background crops
    Returns X, y of the new crops.
    """
    X, y = [], []
    t0 = time.time()
    for k, img_id in enumerate(image_ids):
        objs = parse_voc_xml(os.path.join(voc_dir, "Annotations", img_id + ".xml"))
        img = load_image_rgb(os.path.join(voc_dir, "JPEGImages", img_id + ".jpg"))
        props = selective_search(img, max_proposals=max_props)
        if len(props) == 0:
            continue
        all_boxes = np.array([o["box"] for o in objs], np.float32).reshape(-1, 4)
        ious = np.stack([iou_many(b, props) for b in all_boxes], axis=1) if len(all_boxes) \
            else np.zeros((len(props), 0))
        # positives
        for j, o in enumerate(objs):
            if o["name"] not in CLASS_TO_ID or o["difficult"]:
                continue
            cand = np.where(ious[:, j] >= pos_iou)[0]
            if len(cand):
                for i in rng.choice(cand, min(pos_per_object, len(cand)), replace=False):
                    c = crop_resize(img, props[i])
                    if c is not None:
                        X.append(c); y.append(CLASS_TO_ID[o["name"]])
        # hard negatives
        maxiou = ious.max(axis=1) if ious.shape[1] else np.zeros(len(props))
        neg = np.where(maxiou < neg_iou)[0]
        if len(neg):
            neg = rng.choice(neg, min(300, len(neg)), replace=False)
            p, probs = classify_proposals(model, img, props[neg])
            obj_score = 1.0 - probs[:, BG_ID]
            order = np.argsort(-obj_score)
            for i in order[:hard_neg_per_image]:
                if obj_score[i] < hard_score:
                    break
                c = crop_resize(img, p[i])
                if c is not None:
                    X.append(c); y.append(BG_ID)
        if log_every and (k + 1) % log_every == 0:
            print("  %d/%d images, %d new crops, %.0f s" % (k + 1, len(image_ids), len(X), time.time() - t0))
    X = np.stack(X).astype(np.uint8) if X else np.zeros((0, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    return X, np.array(y, dtype=np.int64)


# ---------------------------------------------------------------------------
# 8b. Bounding-box regression (as in R-CNN): a second small CNN of our own that
#     looks at a proposal (with a little context around it) and predicts how to
#     move and resize it so it fits the object better.
# ---------------------------------------------------------------------------

REG_SIZE = 64                                     # crop size for the regressor
REG_CONTEXT = 1.3                                 # the crop is 30% larger than the box
REG_STD = np.array([0.1, 0.1, 0.2, 0.2], np.float32)   # target scaling, as in Fast R-CNN


def box_to_cxcywh(b):
    b = np.asarray(b, np.float32).reshape(-1, 4)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return b[:, 0] + w / 2, b[:, 1] + h / 2, np.maximum(w, 1), np.maximum(h, 1)


def encode_boxes(props, gts):
    """Regression targets (tx, ty, tw, th) that turn each proposal into its ground truth."""
    px, py, pw, ph = box_to_cxcywh(props)
    gx, gy, gw, gh = box_to_cxcywh(gts)
    t = np.stack([(gx - px) / pw, (gy - py) / ph, np.log(gw / pw), np.log(gh / ph)], axis=1)
    return (t / REG_STD).astype(np.float32)


def decode_boxes(props, t, img_w=None, img_h=None):
    """Apply predicted targets to proposals -> refined (x1, y1, x2, y2) boxes."""
    t = np.asarray(t, np.float32).reshape(-1, 4) * REG_STD
    t[:, 2:] = np.clip(t[:, 2:], -1.0, 1.0)           # never grow or shrink more than e^1
    px, py, pw, ph = box_to_cxcywh(props)
    cx, cy = px + t[:, 0] * pw, py + t[:, 1] * ph
    w, h = pw * np.exp(t[:, 2]), ph * np.exp(t[:, 3])
    out = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    if img_w is not None:
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, img_w)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, img_h)
    return out


def context_crop(img, box, size=REG_SIZE, context=REG_CONTEXT):
    """Crop a box enlarged by `context` (padded with zeros outside the image)."""
    import cv2
    h, w = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = (box[2] - box[0]) * context, (box[3] - box[1]) * context
    x1, y1, x2, y2 = [int(round(v)) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((size, size, 3), np.uint8)
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def perturb_box(box, img_w, img_h, rng, min_iou=0.45, tries=30):
    """A random box around an object, like a rough Selective Search proposal."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    for _ in range(tries):
        dx, dy = rng.uniform(-0.3, 0.3, 2) * (bw, bh)
        sw, sh = np.exp(rng.uniform(-0.4, 0.4, 2))
        cx, cy = x1 + bw / 2 + dx, y1 + bh / 2 + dy
        b = (max(0, cx - bw * sw / 2), max(0, cy - bh * sh / 2),
             min(img_w, cx + bw * sw / 2), min(img_h, cy + bh * sh / 2))
        if b[2] - b[0] >= 8 and b[3] - b[1] >= 8 and iou(b, box) >= min_iou:
            return b
    return None


def make_regression_data(voc_dir, image_ids, rng, per_object=6, min_obj_size=20, log_every=1000):
    """Crops of perturbed boxes around every object of our classes, with the
    targets that would move each one back onto the object.
    Returns X (N, REG_SIZE, REG_SIZE, 3) uint8, T (N, 4) float32, boxes, gt boxes."""
    X, B, G = [], [], []
    t0 = time.time()
    for k, img_id in enumerate(image_ids):
        objs = [o for o in parse_voc_xml(os.path.join(voc_dir, "Annotations", img_id + ".xml"))
                if o["name"] in OBJECT_CLASSES and not o["difficult"]
                and min(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) >= min_obj_size]
        if not objs:
            continue
        img = load_image_rgb(os.path.join(voc_dir, "JPEGImages", img_id + ".jpg"))
        h, w = img.shape[:2]
        for o in objs:
            for _ in range(per_object):
                b = perturb_box(o["box"], w, h, rng)
                if b is not None:
                    X.append(context_crop(img, b)); B.append(b); G.append(o["box"])
        if log_every and (k + 1) % log_every == 0:
            print("  %d/%d images, %d boxes, %.0f s" % (k + 1, len(image_ids), len(X), time.time() - t0))
    B, G = np.array(B, np.float32), np.array(G, np.float32)
    return np.stack(X).astype(np.uint8), encode_boxes(B, G), B, G


REGRESSOR_CFG = {"filters": [32, 64, 128, 256], "convs_per_block": 2, "dense": 256,
                 "dropout": 0.3, "lr": 1e-3, "batch_size": 128}


def build_regressor(cfg=None):
    """Our own CNN for box regression: conv blocks -> GAP -> dense -> 4 numbers."""
    from tensorflow import keras
    from tensorflow.keras import layers
    cfg = {**REGRESSOR_CFG, **(cfg or {})}
    inputs = keras.Input(shape=(REG_SIZE, REG_SIZE, 3), name="context_crop_uint8")
    x = layers.Rescaling(1.0 / 255, name="scale_0_1")(inputs)
    x = layers.RandomContrast(0.2, name="aug_contrast")(x)
    for b, f in enumerate(cfg["filters"], start=1):
        for k in range(cfg["convs_per_block"]):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False, name="r_conv%d_%d" % (b, k + 1))(x)
            x = layers.BatchNormalization(name="r_conv%d_%d_bn" % (b, k + 1))(x)
            x = layers.Activation("relu", name="r_conv%d_%d_relu" % (b, k + 1))(x)
        x = layers.MaxPooling2D(2, name="r_pool%d" % b)(x)
    x = layers.GlobalAveragePooling2D(name="r_gap")(x)
    x = layers.Dense(cfg["dense"], activation="relu", name="r_dense1")(x)
    x = layers.Dropout(cfg["dropout"], name="r_dropout")(x)
    outputs = layers.Dense(4, dtype="float32", name="box_deltas")(x)
    model = keras.Model(inputs, outputs, name="box_regressor")
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"]), loss=keras.losses.Huber(1.0),
                  metrics=["mae"])
    return model


def refine_boxes(regressor, img_rgb, boxes, batch_size=256):
    """Move and resize boxes with the trained regressor."""
    if len(boxes) == 0:
        return np.asarray(boxes, np.float32).reshape(-1, 4)
    crops = np.stack([context_crop(img_rgb, b) for b in boxes])
    t = regressor.predict(crops, batch_size=batch_size, verbose=0)
    h, w = img_rgb.shape[:2]
    return decode_boxes(boxes, t, w, h)


def load_regressor(paths):
    """The trained box regressor if notebook 09 has made one, else None."""
    p = paths.get("regressor")
    if p and os.path.exists(p):
        return load_cnn(p)
    return None


# COCO uses the same names for all 8 of our classes.
COCO_TO_OURS = {c: c for c in OBJECT_CLASSES}


# ---------------------------------------------------------------------------
# 9. Plot helpers
# ---------------------------------------------------------------------------

def plot_history(history, save_path=None):
    """Training/validation accuracy and loss curves side by side."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ep = np.arange(1, len(history["loss"]) + 1)
    ax[0].plot(ep, history["accuracy"], label="train")
    ax[0].plot(ep, history["val_accuracy"], "--", label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, history["loss"], label="train")
    ax[1].plot(ep, history["val_loss"], "--", label="validation")
    best = int(np.argmin(history["val_loss"])) + 1
    ax[1].axvline(best, color="grey", ls=":", label="best val loss (epoch %d)" % best)
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion(cm, labels=CLASSES, normalize=True, save_path=None, title="Confusion matrix"):
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, dtype=np.float64)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = shown[i, j]
            ax.text(j, i, ("%.2f" % v) if normalize else int(v), ha="center", va="center",
                    fontsize=8, color="white" if v > (0.5 if normalize else shown.max() / 2) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 10. Improved training data and training (notebook 14)
#     The data is first built as a list of box records (which image, which box,
#     which label, what kind of example). Crops are cut from the records only
#     after sampling, so the same records can be cropped with different context.
# ---------------------------------------------------------------------------

NEG_MAX_IOU = 0.3      # a background box overlaps no target object by this IoU or more
NEG_MAX_INSIDE = 0.5   # ...and at most half of its own area lies inside any target object

# What each training example is (kept with every record so the mix can be checked)
KINDS = ["target", "random_bg", "nontarget_bg", "coco_bg", "mined_bg", "coco_target"]
KIND = {k: i for i, k in enumerate(KINDS)}
BG_KINDS = [KIND[k] for k in ("random_bg", "nontarget_bg", "coco_bg", "mined_bg")]


def overlap_matrix(boxes, targets):
    """IoU (N, M) and the share of each box's own area inside each target (N, M)."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    t = np.asarray(targets, np.float32).reshape(-1, 4)
    if len(b) == 0 or len(t) == 0:
        z = np.zeros((len(b), len(t)), np.float32)
        return z, z
    ix1 = np.maximum(b[:, None, 0], t[None, :, 0]); iy1 = np.maximum(b[:, None, 1], t[None, :, 1])
    ix2 = np.minimum(b[:, None, 2], t[None, :, 2]); iy2 = np.minimum(b[:, None, 3], t[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ab = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    at = (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1])
    union = np.maximum(ab[:, None] + at[None, :] - inter, 1e-9)
    return inter / union, inter / ab[:, None]


def safe_negative_mask(boxes, target_boxes, max_iou=NEG_MAX_IOU, max_inside=NEG_MAX_INSIDE):
    """True for each box that may be used as background: IoU below max_iou with EVERY
    object of our 8 classes (difficult ones included), and at most max_inside of its
    area inside any of them. Objects of other classes do not matter."""
    n = len(np.asarray(boxes).reshape(-1, 4))
    if len(np.asarray(target_boxes).reshape(-1, 4)) == 0:
        return np.ones(n, bool)
    ious, inside = overlap_matrix(boxes, target_boxes)
    return (ious.max(axis=1) < max_iou) & (inside.max(axis=1) <= max_inside)


def safe_random_boxes(target_boxes, img_w, img_h, rng, n=4, min_size=24, tries=80):
    """Random background boxes that pass safe_negative_mask."""
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        side = rng.uniform(0.1, 0.6) * min(img_w, img_h)
        aspect = rng.choice([0.5, 0.75, 1.0, 1.5, 2.0])
        bw, bh = side * np.sqrt(aspect), side / np.sqrt(aspect)
        if bw < min_size or bh < min_size or bw >= img_w or bh >= img_h:
            continue
        x1, y1 = rng.uniform(0, img_w - bw), rng.uniform(0, img_h - bh)
        box = (x1, y1, x1 + bw, y1 + bh)
        if safe_negative_mask([box], target_boxes)[0]:
            out.append(box)
    return out


def empty_records():
    return {"ds": [], "img": [], "box": [], "y": [], "kind": []}


def add_record(rec, ds, img, box, y, kind):
    rec["ds"].append(ds); rec["img"].append(img); rec["box"].append([float(v) for v in box])
    rec["y"].append(int(y)); rec["kind"].append(int(kind))


def finish_records(rec):
    return {"ds": np.array(rec["ds"], dtype=object), "img": np.array(rec["img"], dtype=object),
            "box": np.array(rec["box"], np.float32).reshape(-1, 4), "y": np.array(rec["y"], np.int64),
            "kind": np.array(rec["kind"], np.int64)}


def concat_records(*recs):
    recs = [r for r in recs if r is not None and len(r["y"])]
    if not recs:
        return finish_records(empty_records())
    return {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}


def take_records(rec, idx):
    return {k: v[idx] for k, v in rec.items()}


def voc_records(voc_dir, ds_name, image_ids, rng, jitter_copies=2, bg_per_image=4, nontarget_copies=1,
                min_obj_size=20, nontarget_min_size=20, log_every=2000):
    """Box records from VOC images.

    - each non-difficult object of our 8 classes: its box + `jitter_copies` shifted boxes, labelled as the class
    - each object of the 12 other VOC classes (cow, horse, sofa, motorbike, ...): its box + `nontarget_copies`
      shifted boxes, labelled BACKGROUND, but only where safe_negative_mask allows it
      (a rider on a horse keeps the horse box out of the background set)
    - `bg_per_image` random boxes that pass safe_negative_mask, labelled background
    """
    rec = empty_records()
    t0 = time.time()
    for k, img_id in enumerate(image_ids):
        root = ET.parse(os.path.join(voc_dir, "Annotations", img_id + ".xml")).getroot()
        size = root.find("size")
        w, h = int(float(size.find("width").text)), int(float(size.find("height").text))
        objs = parse_voc_xml(os.path.join(voc_dir, "Annotations", img_id + ".xml"))
        targets = np.array([o["box"] for o in objs if o["name"] in CLASS_TO_ID], np.float32).reshape(-1, 4)
        for o in objs:
            x1, y1, x2, y2 = o["box"]
            side = min(x2 - x1, y2 - y1)
            if o["name"] in CLASS_TO_ID:
                if o["difficult"] or side < min_obj_size:
                    continue
                for b in [o["box"]] + [jitter_box(o["box"], w, h, rng) for _ in range(jitter_copies)]:
                    add_record(rec, ds_name, img_id, b, CLASS_TO_ID[o["name"]], KIND["target"])
            elif side >= nontarget_min_size:
                cands = [o["box"]] + [jitter_box(o["box"], w, h, rng) for _ in range(nontarget_copies)]
                for b, ok in zip(cands, safe_negative_mask(cands, targets)):
                    if ok:
                        add_record(rec, ds_name, img_id, b, BG_ID, KIND["nontarget_bg"])
        for b in safe_random_boxes(targets, w, h, rng, n=bg_per_image):
            add_record(rec, ds_name, img_id, b, BG_ID, KIND["random_bg"])
        if log_every and (k + 1) % log_every == 0:
            print("  %s %d/%d images, %d records, %.0f s" % (ds_name, k + 1, len(image_ids), len(rec["y"]), time.time() - t0))
    return finish_records(rec)


# ----- COCO (train2017 only: val2017 is kept for testing) -----

COCO_OUR = set(OBJECT_CLASSES)    # COCO uses the same names for our 8 classes


def coco_index(ann):
    """From a COCO instances json -> {image_id: {"file", "w", "h", "objs": [{"name","box","crowd"}]}}"""
    names = {c["id"]: c["name"] for c in ann["categories"]}
    idx = {im["id"]: {"file": im["file_name"], "w": im["width"], "h": im["height"], "objs": []} for im in ann["images"]}
    for a in ann["annotations"]:
        x, y, bw, bh = a["bbox"]
        idx[a["image_id"]]["objs"].append({"name": names[a["category_id"]], "box": (x, y, x + bw, y + bh),
                                           "crowd": int(a.get("iscrowd", 0))})
    return idx


def coco_background_ids(idx):
    """Images whose annotations (crowd regions included) contain none of our 8 classes.
    Images with no annotations at all are left out: nobody checked what is in them."""
    return sorted(i for i, im in idx.items() if im["objs"] and not any(o["name"] in COCO_OUR for o in im["objs"]))


def verify_coco_background(idx, ids):
    """Number of chosen background images that DO contain one of our classes (must be 0)."""
    return sum(any(o["name"] in COCO_OUR for o in idx[i]["objs"]) for i in ids)


def coco_records(idx, image_ids, rng, mode, per_image_bg=4, per_image_obj_bg=2, want=None, jitter_copies=1,
                 min_obj_size=24):
    """Box records from COCO train2017.
    mode "bg":  a background-only image: random boxes + up to per_image_obj_bg of its
                (non-target) object boxes, all labelled background.
    mode "pos": objects of our classes (not crowd, at least min_obj_size) as positives, only for the
                classes in `want` {class id: how many more records are wanted}; plus 2 safe random
                background boxes."""
    rec = empty_records()
    for i in image_ids:
        im = idx[i]
        w, h = im["w"], im["h"]
        targets = np.array([o["box"] for o in im["objs"] if o["name"] in COCO_OUR], np.float32).reshape(-1, 4)
        if mode == "bg":
            assert len(targets) == 0, "a COCO background image has an object of our classes"
            others = [o["box"] for o in im["objs"] if not o["crowd"] and min(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) >= 20]
            if others:
                for j in rng.permutation(len(others))[:per_image_obj_bg]:
                    add_record(rec, "coco", im["file"], others[j], BG_ID, KIND["coco_bg"])
            for b in safe_random_boxes(targets, w, h, rng, n=per_image_bg):
                add_record(rec, "coco", im["file"], b, BG_ID, KIND["coco_bg"])
        else:
            for o in im["objs"]:
                if o["name"] not in COCO_OUR or o["crowd"]:
                    continue
                c = CLASS_TO_ID[o["name"]]
                if min(o["box"][2] - o["box"][0], o["box"][3] - o["box"][1]) < min_obj_size:
                    continue
                if want is not None and want.get(c, 0) <= 0:
                    continue
                for b in [o["box"]] + [jitter_box(o["box"], w, h, rng) for _ in range(jitter_copies)]:
                    add_record(rec, "coco", im["file"], b, c, KIND["coco_target"])
                if want is not None:
                    want[c] -= 1 + jitter_copies
            for b in safe_random_boxes(targets, w, h, rng, n=2):
                add_record(rec, "coco", im["file"], b, BG_ID, KIND["coco_bg"])
    return finish_records(rec)


# ----- sampling -----

def cap_positives(rec, cap, rng):
    """At most `cap` records per object class; VOC records are kept before COCO ones."""
    keep = []
    for c in range(BG_ID):
        idx = np.where(rec["y"] == c)[0]
        voc = idx[rec["kind"][idx] == KIND["target"]]
        coco = idx[rec["kind"][idx] != KIND["target"]]
        voc = rng.permutation(voc)[:cap]
        coco = rng.permutation(coco)[:max(0, cap - len(voc))]
        keep += voc.tolist() + coco.tolist()
    return take_records(rec, np.array(sorted(keep), np.int64))


def mix_background(pos, bg_pool, bg_frac, order):
    """Positives + the first n background records of a fixed random `order` of bg_pool,
    with n chosen so background is bg_frac of the total. Because the order is fixed,
    the 40% set is part of the 50% set, which is part of the 60% set."""
    n_bg = int(round(len(pos["y"]) * bg_frac / (1.0 - bg_frac)))
    if n_bg > len(order):
        print("  only %d background records for the %d wanted" % (len(order), n_bg))
    return concat_records(pos, take_records(bg_pool, order[:n_bg]))


def object_class_weights(y):
    """Per-example weights: object classes weighted inversely to their frequency (mean 1),
    background always 1, so rare classes count more but background is never down-weighted."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)[:BG_ID]
    w = np.ones(NUM_CLASSES)
    present = counts > 0
    w[:BG_ID][present] = counts[present].mean() / counts[present]
    return w[y].astype(np.float32), {CLASSES[c]: round(float(w[c]), 3) for c in range(NUM_CLASSES)}


def record_summary(rec):
    """Counts by class and by kind (for the checks and the report)."""
    by_class = {CLASSES[c]: int((rec["y"] == c).sum()) for c in range(NUM_CLASSES)}
    by_kind = {k: int((rec["kind"] == KIND[k]).sum()) for k in KINDS}
    n = max(1, len(rec["y"]))
    return {"n": int(len(rec["y"])), "bg_frac": round(by_class["background"] / n, 4),
            "by_class": by_class, "by_kind": by_kind}


def crop_records(rec, loaders, context=1.0, out=None, log_every=5000):
    """Cut every record's crop (CROP_SIZE x CROP_SIZE uint8), reading each image once.
    loaders: {ds name: function(image key) -> RGB image}. out: optional array (memmap) to fill.
    Records whose box is too small give a black crop and are reported."""
    n = len(rec["y"])
    X = out if out is not None else np.zeros((n, CROP_SIZE, CROP_SIZE, 3), np.uint8)
    groups = {}
    for i, (ds, im) in enumerate(zip(rec["ds"], rec["img"])):
        groups.setdefault((ds, im), []).append(i)
    bad, t0, done_ = 0, time.time(), 0
    for (ds, im), ii in groups.items():
        img = loaders[ds](im)
        for i in ii:
            c = crop_ctx(img, rec["box"][i], context)
            if c is None:
                bad += 1
            else:
                X[i] = c
        done_ += len(ii)
        if log_every and done_ // log_every != (done_ - len(ii)) // log_every:
            print("  %d/%d crops, %.0f s" % (done_, n, time.time() - t0))
    if bad:
        print("  %d records too small to crop (left black)" % bad)
    return X


# ----- losses -----

def make_loss(cfg):
    """cfg["loss"]: "ce" (plain cross-entropy), "smooth" (cross-entropy with label smoothing
    cfg["label_smoothing"]) or "focal" (focal loss, gamma cfg["focal_gamma"], no smoothing).
    All take one-hot labels, so label smoothing really is applied."""
    from tensorflow import keras
    kind = cfg.get("loss", "ce")
    if kind == "smooth":
        return keras.losses.CategoricalCrossentropy(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    if kind == "focal":
        return keras.losses.CategoricalFocalCrossentropy(alpha=float(cfg.get("focal_alpha", 0.25)),
                                                         gamma=float(cfg.get("focal_gamma", 2.0)))
    return keras.losses.CategoricalCrossentropy()


def check_loss_active(loss, cfg):
    """Prove the loss does what cfg says: for a perfectly confident correct prediction,
    plain cross-entropy is ~0, but with label smoothing 0.1 over 9 classes it is about 1.4,
    because the targets are 0.911 / 0.011 instead of 1 / 0. Returns (value, expected)."""
    import tensorflow as tf
    y = tf.one_hot([0, 3, BG_ID], NUM_CLASSES)
    p = tf.clip_by_value(y, 1e-7, 1.0)
    p = p / tf.reduce_sum(p, axis=1, keepdims=True)
    got = float(loss(y, p))
    kind = cfg.get("loss", "ce")
    if kind == "smooth":
        ls = float(cfg.get("label_smoothing", 0.1))
        t = y.numpy() * (1 - ls) + ls / NUM_CLASSES
        expected = float(np.mean(-np.sum(t * np.log(np.clip(p.numpy(), 1e-7, 1)), axis=1)))
    else:
        expected = 0.0
    return got, expected


def train_v2(cfg, X_train, y_train, X_val, y_val, epochs=40, patience=6, checkpoint_path=None,
             verbose=2, strategy=None):
    """Like train(), but with one-hot labels, the loss from make_loss(cfg), and
    object_class_weights as per-example weights. Returns (model, history, minutes)."""
    import contextlib
    import tensorflow as tf
    from tensorflow import keras
    set_seed()
    tf.keras.backend.clear_session()
    with (strategy.scope() if strategy is not None else contextlib.nullcontext()):
        model = build_model(cfg)
        loss = make_loss(cfg)
        model.compile(optimizer=make_optimizer(cfg.get("optimizer", "adam"), cfg.get("lr", 1e-3)), loss=loss,
                      metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    got, expected = check_loss_active(loss, cfg)
    print("Loss check (%s): %.4f, expected %.4f" % (cfg.get("loss", "ce"), got, expected))
    if cfg.get("loss") == "smooth":
        assert abs(got - expected) < 1e-2 and got > 0.5, "label smoothing is NOT active"
    sw, wmap = object_class_weights(y_train)
    print("class weights:", wmap)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, patience // 2),
                                             min_lr=1e-5, verbose=1)]
    if checkpoint_path:
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss",
                                                            save_best_only=True, verbose=0))
    t0 = time.time()
    h = model.fit(X_train, keras.utils.to_categorical(y_train, NUM_CLASSES), sample_weight=sw,
                  validation_data=(X_val, keras.utils.to_categorical(y_val, NUM_CLASSES)),
                  epochs=epochs, batch_size=cfg.get("batch_size", 256), shuffle=True,
                  callbacks=callbacks, verbose=verbose)
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    return model, hist, (time.time() - t0) / 60


# ----- hard-negative mining -----

def mine_hard_negatives(model, items, rng, context=1.0, max_props=2000, per_image=8, hard_score=0.5,
                        batch_size=512, log_every=500):
    """Iterative hard-negative mining. items yields (ds name, image key, RGB image, target boxes[, proposals]).
    Every Selective Search proposal that passes safe_negative_mask is scored by the CURRENT model;
    the up to `per_image` proposals it most wrongly calls an object (object score >= hard_score)
    become background records. Returns (records, scores)."""
    rec, scores = empty_records(), []
    t0 = time.time()
    for k, item in enumerate(items):
        ds, key, img, targets = item[:4]
        props = item[4] if len(item) > 4 and item[4] is not None else selective_search(img, max_proposals=max_props)
        if len(props) == 0:
            continue
        props = props[safe_negative_mask(props, targets)]
        if len(props) == 0:
            continue
        p, probs = classify_proposals(model, img, props, batch_size=batch_size, context=context)
        obj = 1.0 - probs[:, BG_ID]
        for i in np.argsort(-obj)[:per_image]:
            if obj[i] < hard_score:
                break
            add_record(rec, ds, key, p[i], BG_ID, KIND["mined_bg"])
            scores.append(float(obj[i]))
        if log_every and (k + 1) % log_every == 0:
            print("  mined %d images, %d hard negatives, %.0f s" % (k + 1, len(rec["y"]), time.time() - t0))
    return finish_records(rec), np.array(scores, np.float32)
