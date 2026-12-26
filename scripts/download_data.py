from kaggle.api.kaggle_api_extended import KaggleApi
import os
import zipfile
import tqdm

api = KaggleApi()
api.authenticate()

competition = "siim-covid19-detection"
download_path = "data/"

# The competition is downloaded as one large zip file
api.competition_download_files(competition,path=download_path,quiet=False)

# Only the train folder is needed (train_study_level.csv is already in data/)
with zipfile.ZipFile(download_path+competition+".zip", 'r') as archive:
    images = [f for f in archive.infolist() if f.filename.startswith("train/")]
    for image in tqdm.tqdm(images,desc="Extracting x-rays", unit=" file"):
        archive.extract(image,path=download_path)

print("Cleaning up...")
os.remove(download_path+competition+".zip")
