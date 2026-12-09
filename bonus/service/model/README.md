Put the two files from the Kaggle notebook `m3-bonus-export-scorer` here
(its output folder `outputs/m3/serving/`):

- scorer.onnx      (the version the notebook chose, usually 150 to 350 MB)
- tokenizer.json

They are not in GitHub (too large). The GitHub Actions workflow downloads them from the release `scorer-v1`
and copies them into the Docker image.
