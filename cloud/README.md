# Cloud bundle: Phase 2 benchmark and normalisation pilot (Kaggle / Colab)

This bundle contains code and manifests only. Data is downloaded in the cloud: the train shards of
`hassanjbara/AI4MARS` @ `93dbb79d`, never the test splits.

## Run
1. **Upload the bundle:** Kaggle → Datasets → New Dataset → upload `mars_seg_phase2_cloud_v1.zip` (Private).
   Kaggle may unpack it; the notebook finds the bundle either way.
2. **Import the notebook:** Create → New Notebook → File → Import Notebook → `phase2_cloud.ipynb`.
   Then Add Input → Your Datasets → the uploaded dataset.
3. **Notebook settings:**
   - Accelerator **GPU T4 x2**. Only one GPU is used, so the results are one T4's. Avoid P100.
   - **Internet On**. This needs a phone-verified Kaggle account.
   - Persistence **Files only**, if offered.
4. **Quick smoke test:** `QUICK = True` → Run All, interactively (about 20–30 min).
   - Results go to `/kaggle/working/phase2_cloud_quick/`, separate from the full run.
   - The zip is `phase2_cloud_quick_results.zip`.
5. **Full run:** set `QUICK = False` → **Save Version → Save & Run All (Commit)** (about 1.5–2 h).
   - It keeps running with the browser closed.
   - `/kaggle/working` is saved as the version's output.
6. **Download:**
   - Interactive run: right panel → Output → `/kaggle/working/phase2_cloud_results.zip` → ⋮ → Download.
   - Committed run: open the version → Output tab → download the zip.
   - Put it in `reports/phase2/cloud/` on the local machine.

**Colab:** Runtime → T4/L4/A100 → Run all, and upload the zip when asked. Set `USE_DRIVE = True` so results survive a disconnect.

**Resuming:**
- Re-running skips finished stages; an interrupted stage restarts from its beginning.
- The data and the cache are checked on disk, not trusted from markers. If a new session wiped them, they are rebuilt.
- `run.log` in the results folder keeps the full console and subprocess output.

Command-line equivalent, from the bundle root:
```
pip install -r cloud/requirements-cloud.txt
python cloud/cloud_phase2.py --data /tmp/mars_data --out ./phase2_cloud
```

## What it checks (reproducibility)
| Stage | Must match local |
|---|---|
| integrity | SHA-256 of every bundle file (`cloud/expected.json`) |
| data | byte size of all 13 train shards |
| cache | 15,789 images, 5,361,127,242 bytes, 0 labels re-encoded |
| checks | pipeline checks pass; validation baselines identical (all-soil mIoU 0.092689, all-bedrock 0.124168, same labelled-pixel count) |

## What it measures
| Stage | What it does |
|---|---|
| precision | bf16 / fp16 / fp32 × channels-last on/off at 512, batch 8. bf16 is only offered on GPUs with compute capability ≥ 8.0; T4 is 7.5. |
| sweep | resolution 384–1024 × batch size, growing until out-of-memory, at the chosen precision |
| loader | DataLoader workers 0 → CPU count; picks the fewest workers that give ≥1.5× the GPU's throughput |
| e2e | real data + pretrained model, 150 steps per configuration: throughput, data-wait fraction, peak VRAM and RAM |
| pilot | ImageNet vs training-statistics normalisation; 2 seeds × 600 steps at 512 / batch 8; validation mIoU at native 1024² |

Every benchmark runs in its own process with a 15-minute timeout, so a hung configuration is recorded and skipped.
