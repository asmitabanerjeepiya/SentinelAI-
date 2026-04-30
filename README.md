# SentinelAI — Smart Surveillance System

Local Streamlit app: **YOLOv8** people detection, **restricted zone** sliders, **intrusion / loitering** alerts, optional **Ollama** narrative reports.

## Install

```bash
cd "c:\Users\asmit\Downloads\AI surveillance system"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Optional — for AI reports:

```bash
ollama pull llama3.2:3b
```

## Run

```bash
streamlit run app.py
```

Open the URL shown (usually `http://localhost:8501`). First run downloads `yolov8n.pt` via Ultralytics.

## Notes

- Use the sidebar to upload video, set confidence, loitering seconds, and zone corners **x1, y1, x2, y2**.
- Turn off **Auto-advance** to scrub frames manually.
- **Ollama** must be running locally for generated reports (`ollama serve`).
