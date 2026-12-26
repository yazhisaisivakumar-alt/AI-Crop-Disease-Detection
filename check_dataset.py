import os

dataset_path = "dataset/plantvillage/PlantVillage"

for folder in os.listdir(dataset_path):
    if folder.startswith("Tomato"):
        folder_path = os.path.join(dataset_path, folder)
        images = os.listdir(folder_path)
        print(folder, ":", len(images), "images")