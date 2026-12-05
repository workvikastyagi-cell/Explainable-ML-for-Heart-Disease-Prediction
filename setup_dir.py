from pathlib import Path
import shutil

root = Path(__file__).resolve().parent

# 1. create the folders
for d in ["src", "data", "models", "results"]:
    (root / d).mkdir(exist_ok=True)
    print("ok:", d + "/")

# 2. make src a package
(root / "src" / "__init__.py").touch()

# 3. move loose module files into src/
modules = ["data.py", "models.py", "train.py", "explain.py"]
for name in modules:
    loose = root / name
    if loose.exists():
        shutil.move(str(loose), root / "src" / name)
        print("moved:", name, "-> src/")

# 4. check everything is in place
missing = [n for n in modules + ["__init__.py"] if not (root / "src" / n).exists()]
if (root / "app.py").exists() is False:
    missing.append("app.py (in the project folder)")

if missing:
    print("\nStill missing:", ", ".join(missing))
    print("Download these again from the project files and put them in the right place.")
else:
    print("\nAll set. Now run: python -m src.train")
