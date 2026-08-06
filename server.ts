import express from 'express';
import path from 'path';

const app = express();
const PORT = parseInt(process.env.PORT || '3000', 10);
const rootDir = process.cwd();

app.use(express.json());

// Serve static files from /static
app.use('/static', express.static(path.join(rootDir, 'static')));

// Serve aliases for css & js
app.use('/css', express.static(path.join(rootDir, 'static', 'css')));
app.use('/js', express.static(path.join(rootDir, 'static', 'js')));

// Serve built static files if present
app.use(express.static(path.join(rootDir, 'dist')));

// API Routes
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', framework: 'Express Node', app: 'Inside the Algorithm' });
});

// HTML Page Routes
app.get(['/', '/index.html'], (_req, res) => {
  res.sendFile(path.join(rootDir, 'templates', 'index.html'));
});

app.get(['/dataset', '/dataset.html'], (_req, res) => {
  res.sendFile(path.join(rootDir, 'templates', 'dataset.html'));
});

app.get(['/training', '/training.html'], (_req, res) => {
  res.sendFile(path.join(rootDir, 'templates', 'training.html'));
});

// Fallback to index.html for unmatched GET requests
app.use((req, res, next) => {
  if (req.method === 'GET' && !req.path.startsWith('/api')) {
    res.sendFile(path.join(rootDir, 'templates', 'index.html'));
  } else {
    next();
  }
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on http://0.0.0.0:${PORT}`);
});
