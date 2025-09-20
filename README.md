## Project overview
Train image classifiers on CINIC-10 using a Feed-Forward network and a CNN. Includes a helper script to download the dataset from Kaggle and optional TensorBoard logging.

### Requirements
- Python 3.8+
- pip
- Recommended packages (install as needed):
```bash
python3 -m pip install torch torchvision scikit-learn numpy matplotlib tensorboard opencv-python kaggle
```

### 1) Download the dataset (Kaggle → Google Drive)
- Ensure you have Kaggle API credentials (`kaggle.json`). You can:
  - Place `kaggle.json` in this project directory, or
  - Set `KAGGLE_JSON_PATH=/path/to/kaggle.json`, or
  - Export env vars `KAGGLE_USERNAME` and `KAGGLE_KEY`.
- If using Google Colab, mount Drive first:
```python
from google.colab import drive
drive.mount('/content/drive')
```
- Run the download script (defaults shown):
```bash
chmod +x bash.sh
./bash.sh mengcius/cinic10 /content/drive/MyDrive/cinic10
```
This uses the Kaggle CLI to download and unzip CINIC-10 into `/content/drive/MyDrive/cinic10`.

Note: On local Linux/WSL2, `/content/drive/...` won’t exist. Pass a local path as the second argument, e.g. `./bash.sh mengcius/cinic10 ~/data/cinic10`, and update scripts accordingly.

### 2) Run training
Feed-Forward network:
```bash
python FF_train.py
```
CNN:
```bash
python cnn_train.py
```
By default, `cnn_train.py` expects the dataset at `/content/drive/MyDrive/cinic10` with the standard CINIC-10 split folders: `train/`, `valid/`, `test/`.

### 3) TensorBoard (optional)
- Log directory: `runs/`
- Start from a notebook:
```python
%load_ext tensorboard
%tensorboard --logdir runs --port 6006
```
- Or start from shell:
```bash
tensorboard --logdir runs --port 6006
```
