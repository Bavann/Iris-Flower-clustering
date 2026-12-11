# Iris Flower Clustering Project (Week 3)

A beginner-friendly unsupervised machine-learning mini project based on the Week 3 PDF.

## What this project does
- Loads the Iris dataset from scikit-learn (no separate CSV download required).
- Scales the four flower measurements.
- Uses the Elbow Method to inspect candidate cluster counts.
- Fits K-Means with **k=3**, as required by the assignment.
- Uses PCA to reduce the four features to two dimensions for visualization.
- Compares cluster IDs with the true Iris species labels using a contingency table.
- Saves the trained model and preprocessing objects with `joblib`.

> K-Means cluster numbers are arbitrary. Cluster `0` does not automatically mean Setosa, for example. Use the contingency table to compare clusters with true labels. The true labels are used only for comparison, not for training K-Means.

## 1. Open the folder in VS Code
Extract the ZIP, open the `Iris_Flower_Clustering_Project` folder in VS Code.

## 2. Create and activate a virtual environment (recommended)

Windows CMD:
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

PowerShell:
```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Run the project
```bash
python main.py
```

The program prints the elbow inertia values, cluster comparison table, and PCA variance information. It creates charts in `outputs/` and model files in `models/`.

## Project structure
```text
Iris_Flower_Clustering_Project/
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── visualization.py
│   └── evaluation.py
├── .gitignore
├── main.py
├── requirements.txt
└── README.md
```

## GitHub upload
Create a new empty GitHub repository. In VS Code terminal, from this project folder:
```bash
git init
git add .
git commit -m "Add Iris flower clustering project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the URL with your own repository URL. Do not upload `.venv/` or other ignored files.

## Notes
- Dataset source: the built-in Iris dataset distributed by scikit-learn, originally published by Fisher.
- This is an educational demonstration, not a production classification system.
