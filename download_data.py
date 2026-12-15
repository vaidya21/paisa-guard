import os
import shutil
import kagglehub

def download_paysim():
    os.makedirs("data", exist_ok=True)
    target_path = os.path.join("data", "paysim.csv")

    if os.path.exists(target_path):
        print("Dataset already exists at:", target_path)
        return

    print("Downloading PaySim dataset from Kaggle...")
    path = kagglehub.dataset_download("ealaxi/paysim1")
    for file in os.listdir(path):
        if file.endswith(".csv"):
            shutil.copy(os.path.join(path, file), target_path)
            print("Saved dataset to:", target_path)
            break

if __name__ == "__main__":
    download_paysim()
