"""Scene Object Detector dashboard (Streamlit Community Cloud version of notebook 06).

The code comes from this repository; the trained CNN, the box regressor, the tuned settings, the metrics
and the figures are downloaded once from the Hugging Face model repo that notebook 12 publishes.
Set MODEL_REPO in the app's secrets (or environment) to change where they come from.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # cnn_utils.py sits at the repository root
import cnn_utils as U

DEFAULT_MODEL_REPO = "zohaib-altaf-ai/scene-object-detector-weights"
MAX_SIDE = 800      # big phone photos are shrunk first so a CPU detection stays around 10-20 s

st.set_page_config(page_title="Scene Object Detector", page_icon="📷", layout="wide")


def model_repo():
    try:
        return st.secrets["MODEL_REPO"]
    except Exception:
        return os.environ.get("MODEL_REPO", DEFAULT_MODEL_REPO)


@st.cache_resource(show_spinner="Downloading the trained model (first start only)...")
def load_everything(repo):
    if os.path.isdir(repo):          # a local folder with models/ and results/ (for testing)
        root = repo
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo_id=repo, repo_type="model")
    P = U.get_paths(os.path.join("/tmp", "nn_cep"))      # writable copy of the folder layout
    for key, sub in [("models", "models"), ("results", "results"), ("figures", os.path.join("results", "figures"))]:
        P[key] = os.path.join(root, sub)
    P["model"] = os.path.join(root, "models", "final_cnn.keras")
    P["regressor"] = os.path.join(root, "models", "box_regressor.keras")
    P["metrics"] = os.path.join(root, "results", "metrics.json")
    P["experiments"] = os.path.join(root, "results", "experiments.csv")
    model = U.load_cnn(P["model"])
    reg = U.load_regressor(P)
    sp = os.path.join(root, "results", "detect_settings.json")
    defaults = {**U.DETECT_DEFAULTS, **(U.load_json(sp) if os.path.exists(sp) else {})}
    metrics = U.load_json(P["metrics"]) if os.path.exists(P["metrics"]) else {}
    return P, model, reg, defaults, metrics


P, model, REG, DEFAULTS, METRICS = load_everything(model_repo())
METHODS = {"Selective Search": "selective_search", "Sliding window": "sliding_window"}


def figure(name):
    path = os.path.join(P["figures"], name)
    return path if os.path.exists(path) else None


def show_figure(name, caption):
    path = figure(name)
    if path:
        st.image(path, caption=caption, use_container_width=True)


st.title("Scene Object Detector")
st.caption("CPE461 Neural Networks CEP · our own CNN, trained from scratch on Pascal VOC · classes: "
           + ", ".join(U.OBJECT_CLASSES))

tab_detect, tab_perf = st.tabs(["Detect", "Model performance"])

with tab_detect:
    left, mid, right = st.columns([1, 2, 1.2])
    with left:
        st.subheader("1. Input scene")
        up = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
        cam = st.camera_input("...or take one", label_visibility="collapsed") if st.toggle("Use camera") else None
        st.subheader("2. Detection settings")
        method = st.radio("Region proposals", list(METHODS),
                          index=0 if DEFAULTS["method"] == "selective_search" else 1)
        conf = st.slider("Confidence threshold", 0.05, 0.999, min(float(DEFAULTS["conf_threshold"]), 0.999), 0.001,
                         format="%.3f")
        nms_iou = st.slider("NMS IoU threshold", 0.1, 0.9, float(DEFAULTS["nms_iou"]), 0.05)
        PROPS = [500, 1000, 2000]
        max_props = st.selectbox("Max proposals per image", PROPS,
                                 index=PROPS.index(DEFAULTS["max_proposals"]) if DEFAULTS["max_proposals"] in PROPS else 0)
        DEFAULTS_NOTE = "Scores calibrated (T = %.1f), mirror check %s" % (DEFAULTS.get("temperature", 1.0),
                                                                         "on" if DEFAULTS.get("tta") else "off")
        st.caption(DEFAULTS_NOTE)
        show_props = st.checkbox("Show raw proposals")
        run = st.button("Run detection", type="primary", use_container_width=True)

    source = cam or up
    if source is not None:
        image = Image.open(source).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image = np.asarray(image, dtype=np.uint8)
        if run:
            with st.spinner("Detecting objects..."):
                dets, info = U.detect(model, image, {**DEFAULTS, "method": METHODS[method], "conf_threshold": conf,
                                                     "nms_iou": nms_iou, "max_proposals": int(max_props)},
                                      regressor=REG)
            drawn = U.draw_detections(image, dets, proposals=info["proposals"] if show_props else None)
            with mid:
                st.subheader("3. Detected objects")
                st.image(drawn, use_container_width=True)
            with right:
                counts = {}
                for d in dets:
                    counts[d["label"]] = counts.get(d["label"], 0) + 1
                st.subheader("Scene summary")
                st.markdown("**%d objects found, %d distinct classes**  \n%s" % (
                    len(dets), len(counts),
                    " · ".join("**%s** × %d" % (c, n) for c, n in sorted(counts.items(), key=lambda t: -t[1]))
                    or "No objects above the threshold."))
                st.dataframe(pd.DataFrame([{
                    "#": k + 1, "Class": d["label"], "Conf.": round(d["score"], 2),
                    "Box (x, y, w, h)": "%d, %d, %d, %d" % (d["box"][0], d["box"][1],
                                                            d["box"][2] - d["box"][0], d["box"][3] - d["box"][1])}
                    for k, d in enumerate(dets)], columns=["#", "Class", "Conf.", "Box (x, y, w, h)"]),
                    hide_index=True, use_container_width=True)
                st.markdown(("| Stage | Time |\n|---|---|\n"
                             "| %s proposals (%d boxes) | %.0f ms |\n"
                             "| CNN classification (batched) | %.0f ms |\n"
                             "| Threshold + NMS | %.0f ms |\n"
                             "| **Total** | **%.0f ms** |") % (method, info["n_proposals"], info["ms_proposals"],
                                                              info["ms_cnn"], info["ms_nms"], info["ms_total"]))
        else:
            with mid:
                st.subheader("3. Detected objects")
                st.image(image, caption="Press Run detection", use_container_width=True)
    else:
        with mid:
            st.info("Upload a photo or take one with the camera, then press Run detection.")

with tab_perf:
    st.header("Model performance")
    c = METRICS.get("classifier", {})
    d = METRICS.get("detection", {})
    k1, k2, k3, k4 = st.columns(4)
    fmt = lambda v, spec: format(v, spec) if isinstance(v, (int, float)) else "n/a"
    k1.metric("Test crop accuracy", fmt(c.get("test_accuracy"), ".1%"))
    k2.metric("Macro F1", fmt(c.get("macro_f1"), ".3f"))
    k3.metric("Detection mAP@0.5", fmt(d.get("mAP50"), ".3f"))
    k4.metric("Parameters", fmt(c.get("params"), ","))
    if "precision" in d:
        st.caption("Detection on %s at the dashboard settings: precision %s, recall %s, %s false boxes per image."
                   % (d.get("test_set", "the test set"), fmt(d.get("precision"), ".2f"), fmt(d.get("recall"), ".2f"),
                      fmt(d.get("false_per_image"), ".2f")))
    show_figure("learning_curves.png", "Accuracy and loss per epoch")
    a, b = st.columns(2)
    with a:
        show_figure("confusion_matrix.png", "Confusion matrix (test crops)")
    with b:
        show_figure("pr_curves.png", "Precision-recall per class (detection)")
    per = c.get("per_class", {})
    ap = d.get("AP50", {})
    if per:
        st.dataframe(pd.DataFrame([{"Class": k, "Precision": round(v["precision"], 3), "Recall": round(v["recall"], 3),
                                    "F1": round(v["f1-score"], 3), "Test crops": int(v["support"]),
                                    "AP@0.5": round(ap[k], 3) if k in ap else None} for k, v in per.items()]),
                     hide_index=True, use_container_width=True)
    st.subheader("Architecture comparison experiments")
    show_figure("experiments.png", "Comparison of the experiments on the same validation data")
    if os.path.exists(P["experiments"]):
        df = pd.read_csv(P["experiments"])
        cols = [k for k in ["group", "setting", "best_val_acc", "test_acc", "train_val_gap", "params",
                            "sec_per_epoch", "name", "note", "val_crop_acc", "val_mAP50", "precision", "recall",
                            "false_per_scene", "best_conf"] if k in df.columns]
        st.dataframe(df[cols], hide_index=True, use_container_width=True)
    with st.expander("Network architecture (model.summary)"):
        buf = io.StringIO()
        model.summary(print_fn=lambda s, **k: buf.write(s + "\n"))
        st.code(buf.getvalue(), language=None)
    with st.expander("Inside the network"):
        a, b = st.columns(2)
        with a:
            show_figure("feature_maps.png", "Feature maps")
        with b:
            show_figure("grad_cam.png", "Grad-CAM")
