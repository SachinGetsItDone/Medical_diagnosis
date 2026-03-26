import os

list_of_files = [
    "src/__init__.py",
    "src/model.py",
    "src/utils.py",
    "src/predict.py",
    "src/train.py",

    "app/__init__.py",
    "app/main.py",

    "tests/__init__.py",

    "notebooks/.gitkeep"

    "README.md",
    "requirements.txt",
    "Dockerfile",
    ".gitignore"
]

for filepath in list_of_files:
    filepath = os.path.normpath(filepath)
    dir_path = os.path.dirname(filepath)

    if dir_path != "":
        os.makedirs(dir_path, exist_ok=True)

    if not os.path.exists(filepath):
        with open(filepath, "w") as f:
            pass
print("Project structure created successfully.")