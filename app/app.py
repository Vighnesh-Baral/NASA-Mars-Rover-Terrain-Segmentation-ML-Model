"""AI4Mars terrain segmentation - local Gradio prototype (Phase 5).

UI only: every model / preprocessing step lives in src/inference.py and every drawing step in src/visualize.py.
Runs locally on 127.0.0.1 (not shared, not deployed).

    .venv\\Scripts\\python.exe app\\app.py            # http://127.0.0.1:7860
    .venv\\Scripts\\python.exe app\\app.py --port 7861 --cpu
"""
import argparse
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import project_env  # noqa: E402  (temp/cache dirs on the project drive)

os.environ.setdefault("GRADIO_TEMP_DIR", os.path.join(project_env.DATA, "tmp", "gradio"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

import visualize as viz  # noqa: E402
from inference import DatasetMasks, InputError, MAX_SIDE, MIN_SIDE, TerrainSegmenter  # noqa: E402

EXAMPLES_DIR = os.path.join(HERE, "examples")
EXPORT_DIR = os.path.join(project_env.DATA, "tmp", "app_exports")
EXAMPLES = [
    ("NLB_516984057EDR_F0541412NCAM00386M1.JPG", "Sand ripples beside bedrock"),
    ("NLB_517255082EDR_F0541610NCAM00353M1.JPG", "Big rocks and the rover arm"),
    ("NLB_514327244EDR_F0540668NCAM00354M1.JPG", "Bedrock and rover shadow"),
    ("NLB_451023553EDR_F0310946NCAM00492M1.JPG", "Mixed terrain below a ridge"),
    ("NLB_513880670EDR_F0540388NCAM00271M1.JPG", "Far horizon and sky"),
    ("crop_1024x640_NLB_451023553EDR.png", "Non-square crop (1024x640)"),
    ("not_mars_grace_hopper.jpg", "Not a Navcam image (input check)"),  # public domain, U.S. Navy (matplotlib sample)
]
SEG = None
MASKS = None

CSS = """
.gradio-container {max-width: 1320px !important; margin: auto;}
#hero {background: linear-gradient(120deg, #3b1d12 0%, #7a3417 45%, #c2622d 100%); color: #fff;
       border-radius: 14px; padding: 22px 26px; margin-bottom: 6px;}
#hero h1 {margin: 0 0 6px 0; font-size: 1.75rem; color: #fff;}
#hero p {margin: 0; opacity: .92; font-size: .98rem; color: #fff;}
#hero .chips span {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
       border-radius: 999px; padding: 2px 10px; margin: 10px 6px 0 0; font-size: .8rem; color: #fff !important;}
.legend {display: flex; flex-wrap: wrap; gap: 8px 18px; padding: 6px 2px; font-size: .92rem;}
.legend-item {display: inline-flex; align-items: center; gap: 7px;}
.legend-item i, .dist-label i {display: inline-block; width: 15px; height: 15px; border-radius: 3px;
       border: 1px solid rgba(0,0,0,.35);}
.legend-excluded {background: repeating-linear-gradient(45deg, #3a3a3a 0 4px, #969696 4px 6px);}
.dist {padding: 4px 2px;}
.dist-title {font-weight: 600; font-size: 1rem;}
.dist-sub {font-size: .82rem; opacity: .75; margin-bottom: 10px;}
.dist-row {display: grid; grid-template-columns: 110px 1fr 58px; align-items: center; gap: 10px; margin: 7px 0;}
.dist-label {display: inline-flex; align-items: center; gap: 7px; font-size: .92rem;}
.dist-track {background: rgba(127,127,127,.18); border-radius: 6px; height: 16px; overflow: hidden;}
.dist-bar {display: block; height: 100%; border-radius: 6px; border-right: 1px solid rgba(0,0,0,.25);}
.dist-val {text-align: right; font-variant-numeric: tabular-nums; font-size: .92rem;}
.dist-note {font-size: .78rem; opacity: .75; margin-top: 10px; line-height: 1.35;}
#run-btn {min-height: 46px; font-size: 1.02rem;}
.notes ul {margin-top: 2px;}
.scope {border-radius: 10px; padding: 10px 14px; font-size: .93rem; line-height: 1.45;}
.scope-ok {background: rgba(0,114,178,.10); border: 1px solid rgba(0,114,178,.35);}
.scope-detail {display: block; margin-top: 6px; font-size: .86rem; opacity: .85;}
.scope-warn {background: rgba(230,159,0,.14); border: 1px solid #E69F00;}
.scope-bad {background: rgba(213,94,0,.14); border: 2px solid #D55E00;}
.scope-off {background: rgba(128,128,128,.12); border: 1px solid rgba(128,128,128,.4);}
footer {display: none !important;}
"""

HERO = f"""
<div id="hero">
  <h1>Mars Rover Terrain Segmentation</h1>
  <p>Upload a Curiosity navigation-camera image to see each pixel labelled as soil, bedrock, sand or big rock.
  DeepLabV3+ with a ResNet-50 encoder, trained on NASA JPL's AI4Mars dataset.</p>
  <div class="chips"><span>Expert test mIoU 0.825 (test_min3) / 0.684 (test_min1)</span>
  <span>Sand IoU 0.974 / 0.867</span><span>Runs locally</span></div>
</div>
"""

ABOUT = f"""
**How it works.** The image is converted to greyscale, resized to 512 × 512 (wide or tall images are padded, not
stretched), segmented, and the result is scaled back to the original size. Images must be {MIN_SIDE}–{MAX_SIDE} px per side.

**Limitations.**
- The model knows only four terrain classes. **Sky, rover hardware and anything else in view also receive one of
  them** (often sand or big rock). It cannot detect those regions by itself.
  - For an AI4Mars image, the dataset's official rover and 30 m range masks are applied when the upload is
    pixel-identical to the dataset image.
  - For any other image, paint or upload an ignore mask, or exclude a top band (for example the sky).
- Trained on Curiosity Navcam greyscale frames. Other cameras, colour photos or very different scales are outside
  its training distribution.
- **Brightness/contrast correction:** raw images on NASA's website are brightened and contrast-stretched for
  display, far beyond every training frame. When a greyscale image is brighter or more contrasty than all 14,130
  training frames, it is rescaled to typical training levels before segmentation (colour images are never rescaled:
  doing so made everyday photos harder for the input check to catch) (a note says so, and the views show the
  corrected image). Images within the training range are never changed. Untick the option to turn it off.
- **Input check:** before showing results, the app compares the image with the training images using the model's own
  features. Images outside its training data have their results hidden unless you choose to see them; borderline
  images get a caution instead. "Outside" is about this model, not about Mars: besides everyday photos (people,
  objects, documents), colour or processed Mars photos, other cameras and frames with large bright skies are hidden
  too, because the model has never seen them and its accuracy on them is unknown. It is a guard, not a guarantee: an
  Earth photo of grey gravel or desert can look like Mars terrain and pass, and about 1 % of genuine Navcam images
  get the caution (about 0.1 % are hidden).
- Weakest on **big rock** (rare in the data) and on **thin sand lying over bedrock**, which it tends to call bedrock.
- The percentages describe the model's prediction, **not measured terrain composition**, and this is **not a rover
  safety or traversability assessment**.
"""


def get_seg():
    global SEG, MASKS
    if SEG is None:
        SEG = TerrainSegmenter(device="cpu" if ARGS.cpu else None)
        MASKS = DatasetMasks()
    return SEG, MASKS


def editor_mask(ed):
    """Painted strokes (any layer pixel with alpha > 0) -> bool mask, or None."""
    if not ed or not isinstance(ed, dict):
        return None
    layers = [l for l in (ed.get("layers") or []) if l is not None]
    m = None
    for l in layers:
        a = np.asarray(l)
        if a.ndim == 3 and a.shape[-1] == 4:
            cur = a[..., 3] > 0
            m = cur if m is None else (m | cur)
    return m if m is not None and m.any() else None


def run(image_path, use_dataset_masks, top_pct, painted, mask_file, alpha, show_anyway=False, fix_contrast=True):
    if not image_path:
        raise gr.Error("Please upload an image or pick an example first.")
    try:
        seg, masks = get_seg()
        m = mask_file
        pm = editor_mask(painted)
        if pm is not None:
            if m is not None:
                raise InputError("Use either a painted mask or an uploaded mask file, not both.")
            m = pm
        pred = seg.predict(image_path, ignore_mask=m, filename=os.path.basename(image_path),
                           dataset_masks=masks if use_dataset_masks else None,
                           exclude_top_fraction=(top_pct or 0) / 100.0,
                           contrast="auto" if fix_contrast else "off")
    except InputError as e:
        raise gr.Error(str(e))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if "out of memory" in str(e).lower():
            raise gr.Error("The GPU ran out of memory for this image. Try a smaller image.")
        raise gr.Error(f"Segmentation failed: {type(e).__name__}. See the console for details.")
    if pred.in_scope is False and not show_anyway:
        return blocked(pred)
    return render(pred, alpha, os.path.basename(image_path))


def blocked(pred):
    """Out-of-scope image and the user has not asked to see results: show only the input and the reason."""
    orig = np.repeat(pred.grey[..., None], 3, -1)
    notes = "\n".join(f"- {n}" for n in pred.notes[1:])
    g = pred.info["guard"]
    rank = ("more unusual than every validation image" if g["val_percentile"] >= 99.95 else
            f"more unusual than {g['val_percentile']:.1f} % of validation images")
    md = (f"**Results hidden by the input check** (outside the model's training data, not necessarily "
          f"non-Mars). Distance from the training images {g['relative']:.1f}× "
          f"the typical limit ({rank})." + ("\n\n" + notes if notes else ""))
    return (viz.scope_html(pred), None, None, None, None, orig,
            '<div class="dist-sub">No terrain share: the image is outside what this model was trained on.</div>',
            md, None, None)


def render(pred, alpha, name):
    over = viz.overlay(pred.grey, pred.classes, alpha)
    mask = viz.colorize(pred.classes)
    sand = viz.sand_view(pred.grey, pred.classes)
    orig = np.repeat(pred.grey[..., None], 3, -1)
    bundle = viz.export_bundle(pred, alpha, EXPORT_DIR, stem=name)
    i = pred.info
    run_md = (f"**Run:** {i['input_size']} px · {i['device']} · {i['precision']} · model {i['model_ms']:.0f} ms "
              f"(total {i['total_ms']:.0f} ms)"
              + (f" · peak VRAM {i['peak_vram_gb']:.2f} GB" if "peak_vram_gb" in i else "")
              + f"  \n**Checkpoint:** {i['checkpoint']} (epoch {i['epoch']}, validation mIoU {i['val_mIoU']})"
              + (f"  \n**Excluded:** {', '.join(i['excluded_by'])}" if i["excluded_by"] else ""))
    notes = "\n".join(f"- {n}" for n in pred.notes)
    return (viz.scope_html(pred), (orig, over), over, mask, sand, orig, viz.distribution_html(pred.distribution()),
            run_md + ("\n\n" + notes if notes else ""), bundle, {"pred": pred, "name": name})


def restyle(state, alpha):
    if not state:
        return gr.update(), gr.update()
    pred = state["pred"]
    over = viz.overlay(pred.grey, pred.classes, alpha)
    return (np.repeat(pred.grey[..., None], 3, -1), over), over


def to_editor(image_path):
    """Show the uploaded image as the background of the 'paint to exclude' editor."""
    if not image_path:
        return None
    return {"background": image_path, "layers": [], "composite": None}


def autorun(request: gr.Request):
    """Deep link ?example=N preloads (and then segments) example N - used for screenshots and demos."""
    k = request.query_params.get("example") if request else None
    if k is not None and k.isdigit() and int(k) < len(EXAMPLES):
        return os.path.join(EXAMPLES_DIR, EXAMPLES[int(k)][0]), True
    return gr.update(), False


def build():
    with gr.Blocks(title="Mars Rover Terrain Segmentation", delete_cache=(3600, 3600)) as demo:
        state = gr.State(None)
        go = gr.State(False)
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                # image_mode=None keeps the uploaded pixel format (Gradio's default RGB conversion clips 16-bit
                # images to white); src/inference.load_image does the conversion instead
                image = gr.Image(label="Rover image", type="filepath", sources=["upload", "clipboard"], format="png",
                                 image_mode=None,
                                 height=360, elem_id="input-image")
                gr.Examples([[os.path.join(EXAMPLES_DIR, f)] for f, _ in EXAMPLES], inputs=[image],
                            example_labels=[t for _, t in EXAMPLES], label="Examples (AI4Mars validation images "
                            "never used for training, plus one photo outside the model's scope)", examples_per_page=7)
                alpha = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Overlay opacity")
                with gr.Accordion("Exclude regions (sky, rover hardware…)", open=False):
                    use_ds = gr.Checkbox(True, label="Apply official AI4Mars rover/range masks when the image is "
                                                     "an unmodified dataset image")
                    top = gr.Slider(0, 60, value=0, step=1, label="Exclude the top band of the frame (%)",
                                    info="A simple, user-controlled way to leave out the sky above the horizon.")
                    painted = gr.ImageEditor(label="Paint over areas to exclude", type="numpy",
                                             image_mode="RGBA", sources=[], layers=False, height=320,
                                             brush=gr.Brush(default_size=40, colors=["#ff00ff"],
                                                            color_mode="fixed"),
                                             transforms=[])
                    mask_file = gr.Image(image_mode=None, label="…or upload an ignore mask (white / non-black = exclude)",
                                         type="filepath", sources=["upload"], height=180)
                run_btn = gr.Button("Segment terrain", variant="primary", elem_id="run-btn")
                fix_contrast = gr.Checkbox(True, label="Correct brightness/contrast of display-processed images "
                                                       "(e.g. NASA raw-image website JPEGs)", elem_id="fix-contrast")
                show_anyway = gr.Checkbox(False, label="Show results anyway if the input check hides them", elem_id="show-anyway")
            with gr.Column(scale=7, min_width=360):
                scope = gr.HTML(elem_id="scope")
                slider = gr.ImageSlider(label="Original ⟷ segmentation (drag the handle)", type="numpy",
                                        height=470)
                gr.HTML(viz.legend_html())
                with gr.Tabs():
                    with gr.Tab("Overlay"):
                        over = gr.Image(label="Colour overlay", type="numpy", height=430, format="png")
                    with gr.Tab("Predicted mask"):
                        mask = gr.Image(label="Four-class mask", type="numpy", height=430, format="png")
                    with gr.Tab("Sand highlighted"):
                        sand = gr.Image(label="Predicted sand (yellow, outlined)", type="numpy", height=430,
                                        format="png")
                    with gr.Tab("Original"):
                        orig = gr.Image(label="Model input (greyscale)", type="numpy", height=430, format="png")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=280):
                        dist = gr.HTML('<div class="dist-sub">Run a segmentation to see the predicted terrain '
                                       'share.</div>')
                    with gr.Column(scale=4, min_width=240):
                        info = gr.Markdown(elem_classes=["notes"])
                        files = gr.File(label="Download results (masks, overlay, sand view, stats JSON)")
        with gr.Accordion("About this model and its limitations", open=False):
            gr.Markdown(ABOUT)

        outs = [scope, slider, over, mask, sand, orig, dist, info, files, state]
        ins = [image, use_ds, top, painted, mask_file, alpha, show_anyway, fix_contrast]
        run_btn.click(run, ins, outs, concurrency_limit=1)
        image.change(to_editor, image, painted)  # upload, example click or clear
        alpha.release(restyle, [state, alpha], [slider, over])
        demo.load(autorun, None, [image, go]).then(
            lambda p, g, *a: run(p, *a) if g else [gr.update()] * len(outs),
            [image, go, use_ds, top, painted, mask_file, alpha, show_anyway, fix_contrast], outs)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu", action="store_true", help="force CPU inference (fp32)")
    ARGS = ap.parse_args()
    os.makedirs(os.environ["GRADIO_TEMP_DIR"], exist_ok=True)
    get_seg()  # load the model once at start-up, before serving
    print("Model ready:", SEG.info, "| dataset masks available:", MASKS.available, flush=True)
    theme = gr.themes.Soft(primary_hue="orange", secondary_hue="amber", neutral_hue="slate",
                           font=["Segoe UI", "system-ui", "Helvetica Neue", "Arial", "sans-serif"])
    build().queue(max_size=16).launch(server_name="127.0.0.1", server_port=ARGS.port, share=False,
                                      max_file_size="25mb", theme=theme, css=CSS, show_error=True,
                                      allowed_paths=[EXAMPLES_DIR], footer_links=[])
