from pathlib import Path 

#this is the path to the project root directory, which is the parent directory of the config.py file.
#__file__ is a special variable in Python that contains the path to the current file. By using Path(__file__).parent, we can get the directory that contains the config.py file, which is the project root directory. This allows us to easily reference other files and directories in our project relative to the project root.
PROJECT_ROOT = Path(__file__).parent 
#path of data will be C:\Users\_____ data because the data directory is a subdirectory of the project root directory. By using PROJECT_ROOT / "data", we can construct the full path to the data directory relative to the project root, which makes it easier to manage and access data files throughout the project.

#Data 
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

#these three variables define the paths to the raw and processed data directories, which are subdirectories of the data directory. By using the / operator, we can easily construct the full path to these directories relative to the project root.
#in a nutshell , this code sets up the directory structure for the project and defines the paths to the data directories, making it easier to manage and access data files throughout the project.

HF_DATASET_ID = "PranomVignesh/MRI-Images-of-Brain-Tumor"

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)

#glioma is a type of tumor that occurs in the brain and spinal cord
#meningioma is a type of tumor the arises from the meninges, which are the protective membranes that surround the brain and spinal cord
#notumor is a class that represents the absence of a tumor in the brain
#pituitary is a type of tumor that occurs in the pituitary gland, which is a small gland located at the base of the brain that produces hormones that regulate various bodily functions.

IMAGE_SIZE = 224 
#ResNet18 expected input 

VAL_SPLIT_RATIO = 0.2
RANDOM_SEED = 42

#DATALOADER
BATCH_SIZE = 32
NUM_WORKERS = 4
PIN_MEMORY = True

#NORMALIZATION
IMAGENET_MEAN = [0.485, 0.456, 0.406] #mean 
IMAGENET_STD = [0.229, 0.224, 0.225] #std deviation


MODELS_DIR = PROJECT_ROOT / "models"