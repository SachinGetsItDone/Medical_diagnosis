import sys
from pathlib import Path
from datasets import load_dataset
from PIL import Image 
#pil is to handle image data in python 
from sklearn.model_selection import train_test_split
from src.config import (
    HF_DATASET_ID,
    CLASS_NAMES,
    NUM_CLASSES,
    IMAGE_SIZE,
    RANDOM_SEED,
    VAL_SPLIT_RATIO,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR
)

def download_dataset() -> dict:
    """
    Download the dataset from Hugging Face and return it as a dictionary.
    """
    print(f"Downloading dataset from Hugging Face: {HF_DATASET_ID}...")
    dataset = load_dataset(HF_DATASET_ID, trust_remote_code = True)
    #this is because some datasets on Hugging Face may require custom code to load and process the data. By setting trust_remote_code to True, we allow the load_dataset function to execute any custom code provided by the dataset author, which can help ensure that the dataset is loaded correctly and efficiently.
    return dataset

def _save_image(image: Image.Image, path: Path) -> None:
    #path is the location where the image will be saved
    #image is the image object that we want to save 
    """
    Save an image to the specified path.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    path.parent.mkdir(parents = True, exist_ok=True)
    image.save(path)

def _get_class_name(label: int) -> str:
    #why int? int is because the label is an int that represents the class of the image
    """
    map the integer label to the corresponding class name.
    """
    if label < 0 or label >= NUM_CLASSES:
        raise ValueError(f"Invalid label: {label}. Must be between 0 and {NUM_CLASSES - 1}.")
    return CLASS_NAMES[label]

def structure_split(dataset_split, split_name: str) -> None:
    """
    Structure the dataset into the desired format and save it to disk.
    """
    count = 0 #to keep track of the number of images processed
    for idx, sample in enumerate(dataset_split): #this dataset_split is the split of the dataset that we want to structure (train, val, test)
        class_name = _get_class_name(sample["label"])
        filename = f"{split_name}_{class_name}_{idx}.jpg"
        save_path = PROCESSED_DATA_DIR / split_name / class_name / filename
        print(sample.keys())
        _save_image(sample["image"], save_path)
        count += 1

    print(f"Processed {count} images for the {split_name} split.")
    return count 

def create_val_from_train(train_split) -> tuple:
    """
    Create a validation split from the training split.
    """
    labels = [sample["label"] for sample in train_split]
    train_idx, val_idx = train_test_split(
        range(len(labels)),
        test_size = VAL_SPLIT_RATIO,
        stratify=labels,
        random_state=RANDOM_SEED
    )
    #stratify is to ensure that the distribution of classes in the training and validation splits is similar to the original distribution in the dataset. By stratifying based on the labels, we can ensure that each class is represented proportionally in both splits, which can help improve the performance of our model.
    return train_idx, val_idx

def run_ingestion():
    # "full ingestion pipeline to download, structure and save the dataset to disk
    if PROCESSED_DATA_DIR.exists() and any(PROCESSED_DATA_DIR.iterdir()):
        #iterdir() is to check if the directory is empty or not
        print(f"Processed data directory already exists and is not empty: {PROCESSED_DATA_DIR}")
        return 
    dataset = download_dataset()


    train_key = "Training" if "Training" in dataset else "train"
    #this line checks if the dataset contains a split named "training". If it does, it assigns the string "training" to the variable train_key. If it does not, it assigns the string "train" to train_key. This is done to handle cases where different datasets may use different naming conventions for their splits (e.g., some may use "training" while others may use "train").
    #in short , this line is to ensure that we can access the training split of the dataset regardless of the naming convention used by the dataset.
    #you might wonder why training and train? because some datasets use "training" while others use "train" to refer to the training split. This line of code is a way to handle both cases and ensure that we can access the training split regardless of the naming convention used by the dataset.

    test_key = "Testing" if "Testing" in dataset else "test"
    #similar to the previous line, this line checks if the dataset contains a split named "Testing". If it does, it assigns the string "Testing" to the variable test_key. If it does not, it assigns the string "test" to test_key. This is done to handle cases where different datasets may use different naming conventions for their splits (e.g., some may use "Testing" while others may use "test").

    train_data = dataset[train_key]
    test_data = dataset[test_key]

    train_idx, val_idx = create_val_from_train(train_data)

    print(f"\n Split size - Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_data)}")

    train_subset = train_data.select(train_idx)
    structure_split(train_subset, "train")
    val_subset = train_data.select(val_idx)
    structure_split(val_subset, "val")
    structure_split(test_data, "test")

    print("Data ingestion completed successfully.")

    for split_dir in sorted(PROCESSED_DATA_DIR.iterdir()):
        if split_dir.is_dir():
            total = sum(1 for _ in split_dir.rglob("*.jpg"))
            #rglob is to recursively count all the jpg files in the split directory and its subdirectories. This allows us to get the total number of images in each split (train, val, test) after the ingestion process is complete.
            classes = [d.name for d in split_dir.iterdir() if d.is_dir()]
            print(f"{split_dir.name} - Total Images: {total}, Classes: {classes}")

if __name__ == "__main__":
    run_ingestion()