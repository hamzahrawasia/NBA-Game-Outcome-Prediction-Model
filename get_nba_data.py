# download_nba_data.py
import kaggle
import os
import shutil
from kaggle.api.kaggle_api_extended import KaggleApi

kaggle_json_path = "./kaggle.json"  # change this to where your kaggle.json actually is

# Set up ~/.kaggle and copy API key
kaggle_dir = os.path.join(os.path.expanduser("~"), ".kaggle")
os.makedirs(kaggle_dir, exist_ok=True)
shutil.copy(kaggle_json_path, os.path.join(kaggle_dir, "kaggle.json"))

try:
    os.chmod(os.path.join(kaggle_dir, "kaggle.json"), 0o600)
except PermissionError:
    pass

api = KaggleApi()
api.authenticate()

dataset = "eoinamoore/historical-nba-data-and-player-box-scores"
target_path = "./nba_data"
os.makedirs(target_path, exist_ok=True)

api.dataset_download_files(dataset, path=target_path, unzip=True)


print("Files in dataset:")
for file in os.listdir(target_path):
    print(file)
