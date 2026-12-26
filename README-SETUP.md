# Sentiment Studio frontend and Render files

## File placement

Copy these files into your existing FastAPI project:

- `static/index.html` -> your project's `static/index.html`
- `requirements.txt` -> project root
- `runtime.txt` -> project root

Your existing backend expects `static/index.html`, so keep that path unchanged.

## Run locally

Activate your virtual environment, then install dependencies:

```cmd
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000

## Render deployment

Create a **Web Service** connected to your Git repository.

- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Make sure the repository contains:

```text
project/
├── main.py
├── requirements.txt
├── runtime.txt
├── Artifacts/
│   ├── BiGRU_Modle.keras
│   └── tokenizer.pkl
└── static/
    └── index.html
```

The frontend calls `/health` and `/predict` on the same origin, so no separate frontend hosting or CORS configuration is needed.

## Notes

- The runtime file pins Python 3.12.8. If Render no longer offers that exact patch version, update `runtime.txt` to a supported Python 3.12 patch version.
- TensorFlow installation and model loading can make the first deployment take several minutes and use substantial memory. Check Render's current instance memory limits before choosing a low-memory instance.
- Do not commit secrets or private credentials to the repository.
