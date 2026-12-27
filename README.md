# Lung Cancer Detection with Explainable AI (PulmoVision AI)

Classifies lung CT scan images into four classes with a ResNet50 model, and uses Grad-CAM heatmaps to show which parts of the image influenced the result.

> **Medical disclaimer:** This is an experimental research and learning project. Its predictions and heatmaps are **not** medical diagnoses and must not be used for clinical decisions.

| Property | Value |
|---|---|
| Model | ResNet50 (transfer learning, frozen backbone) |
| Input | 224 × 224 RGB image |
| Classes | Adenocarcinoma, Large Cell Carcinoma, Normal, Squamous Cell Carcinoma |
| Test accuracy | ≈ 79.68 % |

## Run the app

You need [Git](https://git-scm.com) and Python 3.10 to 3.13. On Windows, in Command Prompt:

```
git clone https://github.com/syedumer005/Lung-Cancer-AI.git
cd Lung-Cancer-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, use `source venv/bin/activate` instead of `venv\Scripts\activate`.

The app opens at http://localhost:8501. Pick one of the sample scans or upload your own.

### The model file

The trained model (`ct_resnet_best_model.keras`, about 314 MB) is too large for a normal GitHub commit, so it is attached to the [v1.0 release](https://github.com/syedumer005/Lung-Cancer-AI/releases). The app downloads it on first run and saves it as `backend/models/lung_cancer_resnet50.keras`. You can also put the file there yourself, or set a `MODEL_URL` environment variable to download it from somewhere else.

## Project structure

```
app.py              Streamlit app (the main way to use the project)
sample_images/      One sample CT image per class
backend/main.py     Optional FastAPI backend
backend/models/     Model file and its configuration
backend/tests/      Backend tests
frontend/           Optional React website that uses the backend
```

## Optional: backend and website

The backend needs the model file in `backend/models/`. Running the Streamlit app once puts it there.

```
pip install -r backend/requirements.txt
cd backend
python main.py
```

The API runs at http://localhost:8000, with interactive docs at http://localhost:8000/docs.

| Endpoint | What it does |
|---|---|
| `GET /health` | Shows whether the model is loaded |
| `POST /predict` | Returns the predicted class and all four probabilities |
| `POST /explain` | Same as `/predict`, plus Grad-CAM heatmap and overlay images |

For the website, install [Node.js](https://nodejs.org), then in a second window:

```
cd frontend
npm install
npm run dev
```

It opens at http://localhost:3000.

## Tests

The tests use a tiny stand-in model, so they don't need the real one.

```
pip install -r backend/requirements.txt pytest httpx
cd backend
pytest tests
```

## Credits
- Syed Umer S: dataset collection, literature survey, repository setup and model release
- Manikandan S: model training, Grad-CAM, backend and website
  
Built by [Syed Umer S](https://github.com/syedumer005) and [Manikandan S](https://github.com/Manikandan0-0). The original repository is [Manikandan0-0/Lung-Cancer-AI](https://github.com/Manikandan0-0/Lung-Cancer-AI).
