"""
dataset pipeline: 
transform 
imagefolder loading 
dataloader construction

Design decisions:
train gets augmentations to reduce overfitting
validation and test get only normalization to evaluate the model on real data
image size is set to 224x224 for compatibility with pretrained models and to reduce computational load
all dataloaders are built through single factory function to ensure consistency and reduce code duplication
"""


from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import (
    BATCH_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    NUM_WORKERS,
    PIN_MEMORY, #PIN_memory is a flag that tells the dataloader to copy the data to the gpu memory before returning it.
    PROCESSED_DATA_DIR
)

def get_train_transforms() -> transforms.Compose:
    """
    Augmentations for training data to reduce overfitting and improve generalization.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale = (0.8, 1.0)),
        transforms.RandomHorizontalFlip(p = 0.5),
        transforms.RandomRotation(degrees = 15),
        transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2, hue = 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean = IMAGENET_MEAN, std = IMAGENET_STD)
    ])

def get_eval_transforms() -> transforms.Compose:
    """ 
    deterministic pipeline for validation and testing
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean = IMAGENET_MEAN, std = IMAGENET_STD)
    ])
#you might wonder that resized to image size + 32 in previous fxn and now resize to image size again?
#the reason is that in training we want to have some randomness in cropping to help the model generalize better, while in validation and testing we want a consistent size for evaluation.
#and consistent size mean we want to resize directly to the target image size without any random cropping.
#so basically in training we resize to a slightly larger size and then randomly crop to the target size, while in validation and testing we resize directly to the target size.



# we have a data/processed/ directory with subdirectories for each split (train, val, test) and each split directory contains subdirectories for each class (glioma, meningioma, notumor, pituitary) with the corresponding images.
#this fucntion below will load the images from the specified split directory using torchvision's ImageFolder, which expects a directory structure where each class has its own subdirectory containing the images for that class. The function also applies the appropriate transformations based on whether it's loading training data (with augmentations) or validation/test data (without augmentations).

def _build_image_folder(split: str) -> datasets.ImageFolder:
    """ 
    load a split directory as an ImageFolder dataset 
    
    Raises FileNotFoundError if the split directory does not exist.
    so you catch bad paths early and provide a clear error message.
    """
    split_path = PROCESSED_DATA_DIR / split
    if not split_path.exists():
        raise FileNotFoundError(f"Split directory not found: {split_path}")
    
    transforms = get_train_transforms() if split == "train" else get_eval_transforms()

    dataset = datasets.ImageFolder(root = str(split_path), transform = transforms)

    if len(dataset) == 0:
        raise RuntimeError(f"No images found in split directory: {split_path}")
    
    return dataset

def get_dataloader(
        split: str,
        batch_size: int = BATCH_SIZE,
        shuffle: bool | None = None,
        num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """
    Factory function to create a Dataloader for a given split (train, val, test).
    Args:
    split: one of train, val, test
    batch_size override default batch size if needed
    shuffle: defaults to true for train false otherwise 
    num_workers: override default num workers if needed

    returns:
    configured dataloader ready for iteration in training or evaluation loop
    """

    if split not in ["train", "val", "test"]:
        raise ValueError(f"Invalid split: '{split}'. Must be one of 'train', 'val', 'test'.")
    
    dataset = _build_image_folder(split)
    
    if shuffle is None:
        shuffle = (split == "train")
    
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        drop_last=(split == "train") #it is to ensure all the batches are of same size.
        #how it ensures that is that if drop_last is set to True, the dataloader will drop the last batch if it is smaller than the specified batch size. This is particularly useful during training to maintain consistent batch sizes, which can help with stable training and efficient use of GPU memory. For validation and testing, we typically want to evaluate on all available data, so we set drop_last to False to include any smaller final batch.

    )
    return loader

def get_all_dataloaders(
        batch_size : int = BATCH_SIZE,
) -> dict[str, DataLoader]:
    """
    Convenience function to get dataloaders for all splits in one call.
    Returns a dictionary with keys 'train', 'val', 'test' and corresponding dataloaders as values.
    """
    return {
        split: get_dataloader(split, batch_size=batch_size)
        for split in ["train", "val", "test"]
    }

def verify_pipeline() -> None:
    """
    Quick function to verify that the dataset pipeline is working as expected.
    It tries to create dataloaders for all splits and prints the number of batches in each.
    """

    loaders = get_all_dataloaders(batch_size = 16) #using smaller batch size for quick verification

    train_dataset = loaders["train"].dataset
    print(f"class to index mapping: {train_dataset.class_to_idx}\n")

    for split_name, loader in loaders.items():
        images, labels = next(iter(loader))
        print(
            f"{split_name} dataloader: {len(loader)} batches, "
            f"batch shape: {images.shape}, labels shape: {labels.shape}"
            f"labels: {labels}"
            f"data types: images - {images.dtype}, labels - {labels.dtype}, "
            f"value range: images - [{images.min().item()}, {images.max().item()}], "
        )

if __name__ == "__main__":
    verify_pipeline()

