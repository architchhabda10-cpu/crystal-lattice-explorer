# Crystal Lattice Explorer Web App

This version is prepared for browser deployment with Streamlit.

## Local run

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Hosted deployment

### Streamlit Community Cloud

1. Push this folder to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app from the repository.
4. Set the main file to `streamlit_app.py`.
5. Deploy.

### Render

Use these settings:

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run streamlit_app.py --server.port $PORT --server.address 0.0.0.0`

## Files

- `streamlit_app.py`: web UI
- `crystal_core.py`: shared crystallography and diffraction logic
- `main.py`: existing desktop PyQt version
