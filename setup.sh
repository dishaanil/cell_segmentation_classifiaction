mkdir -p ~/.kaggle
mv kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
pip install -q kaggle segmentation-models-pytorch timm opencv-python scikit-image pandas tqdm
kaggle competitions download -c cell-segmentation-cs-gy-6643
unzip -q cell-segmentation-cs-gy-6643.zip -d data_folder
unzip -q val.zip -d val