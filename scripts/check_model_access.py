"""Check that our Hugging Face account can download each model we may use.

Only asks for the weight file's metadata, nothing big is downloaded.

$env:HF_TOKEN = "hf_..."          # PowerShell, or log in once with: huggingface-cli login
python scripts/check_model_access.py
"""

import os

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

MODELS = [
    "MahmoodLab/UNI2-h",
    "MahmoodLab/CONCH",
    "MahmoodLab/TITAN",
    "paige-ai/Virchow2",
    "bioptimus/H-optimus-0",
    "owkin/phikon-v2",
]
WEIGHTS = (".safetensors", ".bin", ".pth", ".pt")

token = os.environ.get("HF_TOKEN") or None
api = HfApi(token=token)
try:
    print(f"logged in as {api.whoami()['name']}\n")
except Exception:
    print("not logged in: set HF_TOKEN or run `huggingface-cli login`\n")

for repo in MODELS:
    try:
        weights = [f for f in api.list_repo_files(repo) if f.endswith(WEIGHTS)]
        meta = get_hf_file_metadata(hf_hub_url(repo, weights[0]), token=api.token)
        print(f"OK         {repo}  ({weights[0]}, {meta.size / 1e9:.1f} GB)")
    except GatedRepoError:
        print(f"NO ACCESS  {repo}  (check huggingface.co/settings/gated-repos)")
    except HfHubHTTPError as e:
        code = e.response.status_code if e.response is not None else e
        print(f"ERROR      {repo}  ({code})")
