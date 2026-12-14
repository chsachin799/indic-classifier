# Running Teacher Training on Kaggle (Free GPU)

Kaggle provides **30 GPU hours/week** (resets Saturday 00:00 UTC, max 12 hours per session).

## Step-by-step instructions

1. **Create a new Notebook on Kaggle:**
   - Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook** (or **File → Import Notebook** and upload `notebooks/kaggle_train.ipynb`).
2. **Enable GPU & Internet:**
   - In the right-hand **Notebook options** panel:
     - Set **Accelerator** to **GPU T4 x2** (or **GPU P100**).
     - Toggle **Internet** to **On** (required to clone the GitHub repo, download `AmazonScience/massive`, and download Hugging Face backbones).
3. **Add `HF_TOKEN` as a Kaggle Secret (recommended):**
   - In the top menu, click **Add-ons → Secrets → Add Secret**.
   - Label: `HF_TOKEN`
   - Value: your Hugging Face write token (from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).
   - Toggle the secret **On** for this notebook.
4. **Run the notebook:**
   - Click **Run All** (or run cells top-to-bottom).
   - Each run saves `metrics.json`, `val_preds.json`, and `best_checkpoint/` under `/kaggle/working/outputs/`.
5. **Download outputs:**
   - After the run finishes, open the **Output** tab on the right (`/kaggle/working/outputs/`).
   - Download `metrics.json` and `val_preds.json` for each run into your local `results/` folder (e.g., `results/teacher_muril_metrics.json`, `results/teacher_muril_val_preds.json`).
