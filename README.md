# Inside the Algorithm - Machine Learning Visualizer

An interactive visualizer to understand machine learning algorithms, dataset preprocessing, decision boundaries, hyperparameter tuning, and model training in real time.

The Flask backend (`app.py` + `ml/`) is the fully-integrated version: it
generates/accepts real datasets, profiles them with scikit-learn, recommends
algorithms with reasons attached, preprocesses the data, and streams live
training progress to the browser over Socket.IO as it actually trains. The
Node/Express path (`server.ts`) serves the same-looking pages as static
assets only - it isn't wired to `ml/`, so use the Flask path below to see
real model training.

## 🐍 Running with Python Flask (the real ML backend)

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Flask + Socket.IO server**:
   ```bash
   python app.py
   ```

3. Open your browser at `http://localhost:5000` (override with the `PORT`
   env var, e.g. `PORT=3000 python app.py`).

Open your browser at `http://localhost:3000`. This mode serves
`dataset.html` / `training.html` as static pages and does not talk to the
Python ML backend.

