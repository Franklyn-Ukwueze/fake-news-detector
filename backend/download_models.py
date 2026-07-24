from huggingface_hub import hf_hub_download
import os

REPO = os.environ.get("HF_REPO", "your-username/your-repo-name")  
FILES = ["tfidf_vectorizer.pkl", "ensemble.pkl", "logistic_regression.pkl", 
         "random_forest.pkl", "svm.pkl", "feature_names.json"]

def download_models():
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    os.makedirs(models_dir, exist_ok=True)

    for f in FILES:
        path = os.path.join(models_dir, f)
        if not os.path.exists(path):
            hf_hub_download(repo_id=REPO, filename=f, local_dir=models_dir)