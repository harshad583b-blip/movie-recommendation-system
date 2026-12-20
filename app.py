import json
import os
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(BASE_DIR, "the-movies-dataset", "movies_metadata.csv")
RATINGS_PATH = os.path.join(BASE_DIR, "the-movies-dataset", "ratings_small.csv")


def parse_genres(genres_str):
    try:
        genres = json.loads(str(genres_str).replace("'", '"'))
        return [g["name"] for g in genres]
    except Exception:
        return []


print("Loading dataset...")
meta = pd.read_csv(META_PATH, low_memory=False)
meta = meta[["id", "original_title", "original_language", "genres"]]
meta = meta.rename(columns={"id": "movieId"})
meta = meta[meta["original_language"] == "en"]
meta["movieId"] = pd.to_numeric(meta["movieId"], errors="coerce")
meta["genres"] = meta["genres"].apply(parse_genres)

ratings = pd.read_csv(RATINGS_PATH)
ratings = ratings[["userId", "movieId", "rating"]]
ratings["movieId"] = pd.to_numeric(ratings["movieId"], errors="coerce")

data = pd.merge(ratings, meta, on="movieId", how="inner")
matrix = data.pivot_table(index="userId", columns="original_title", values="rating")

# Build fast title -> genres lookup
genres_map = (
    meta.drop_duplicates(subset=["original_title"])
    .set_index("original_title")["genres"]
    .to_dict()
)
all_movies = sorted(matrix.columns.tolist())
print(f"Ready! Loaded {len(all_movies)} movies and {len(ratings)} ratings.")


def pearson_r(s1, s2):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s1_c = s1 - s1.mean()
        s2_c = s2 - s2.mean()
        denom = np.sqrt(np.sum(s1_c ** 2) * np.sum(s2_c ** 2))
        if denom == 0 or np.isnan(denom):
            return np.nan
        return float(np.sum(s1_c * s2_c) / denom)


def recommend(input_movie, n=10, similar_genre=True, genre_weight=0.1):
    if input_movie not in matrix.columns:
        return None
    input_genres = genres_map.get(input_movie, [])
    input_series = matrix[input_movie]

    results = []
    for title in matrix.columns:
        if title == input_movie:
            continue

        cor = pearson_r(input_series, matrix[title])
        if np.isnan(cor):
            continue

        temp_genres = genres_map.get(title, [])
        if similar_genre and len(input_genres) > 0:
            same_count = int(np.sum(np.isin(input_genres, temp_genres)))
            cor += genre_weight * same_count

        results.append(
            {
                "title": title,
                "correlation": round(float(cor), 2),
                "genres": temp_genres,
            }
        )

    results.sort(key=lambda r: r["correlation"], reverse=True)
    return results[:n]


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Movie Recommendation Engine</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      padding: 2rem 1rem;
    }
    .container {
      max-width: 900px;
      margin: 0 auto;
    }
    header {
      text-align: center;
      margin-bottom: 2rem;
    }
    header h1 {
      font-size: 2rem;
      font-weight: 700;
      color: #f8fafc;
      margin-bottom: 0.4rem;
    }
    header p {
      color: #94a3b8;
      font-size: 0.95rem;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 1.5rem;
      margin-bottom: 1.5rem;
    }
    .form-grid {
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 1rem;
    }
    @media (max-width: 640px) {
      .form-grid { grid-template-columns: 1fr; }
    }
    label {
      display: block;
      font-size: 0.85rem;
      font-weight: 600;
      color: #cbd5e1;
      margin-bottom: 0.4rem;
    }
    input[type="text"], input[type="number"] {
      width: 100%;
      padding: 0.65rem 0.85rem;
      border-radius: 8px;
      border: 1px solid #475569;
      background: #0f172a;
      color: #f8fafc;
      font-size: 0.95rem;
      outline: none;
    }
    input[type="text"]:focus, input[type="number"]:focus {
      border-color: #38bdf8;
    }
    .options-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 1.5rem;
      margin-top: 1rem;
    }
    .checkbox-label {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      font-size: 0.9rem;
      color: #cbd5e1;
      cursor: pointer;
      margin: 0;
    }
    .range-wrap {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      font-size: 0.9rem;
      color: #cbd5e1;
    }
    button {
      margin-top: 1.25rem;
      width: 100%;
      padding: 0.75rem;
      border: none;
      border-radius: 8px;
      background: #38bdf8;
      color: #0f172a;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      transition: background 0.15s;
    }
    button:hover { background: #7dd3fc; }
    button:disabled { background: #475569; color: #94a3b8; cursor: not-allowed; }
    .status {
      margin-top: 0.75rem;
      font-size: 0.9rem;
      color: #94a3b8;
      text-align: center;
    }
    .status.error { color: #f87171; }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 0.5rem;
    }
    th, td {
      text-align: left;
      padding: 0.75rem 0.6rem;
      border-bottom: 1px solid #334155;
      font-size: 0.92rem;
    }
    th {
      color: #94a3b8;
      font-weight: 600;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .score {
      font-weight: 700;
      color: #38bdf8;
    }
    .badge {
      display: inline-block;
      background: #0f172a;
      border: 1px solid #334155;
      color: #cbd5e1;
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
      font-size: 0.78rem;
      margin: 0.1rem 0.2rem 0.1rem 0;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Movie Recommendation Engine</h1>
      <p>Pearson correlation on user ratings + genre matching</p>
    </header>

    <div class="card">
      <form id="rec-form">
        <div class="form-grid">
          <div>
            <label for="movie">Movie Title</label>
            <input type="text" id="movie" list="movies-list" placeholder="e.g. The Dark Knight" value="The Dark Knight" required />
            <datalist id="movies-list"></datalist>
          </div>
          <div>
            <label for="count">Number of Recommendations</label>
            <input type="number" id="count" min="1" max="30" value="10" required />
          </div>
        </div>

        <div class="options-row">
          <label class="checkbox-label">
            <input type="checkbox" id="similar-genre" checked />
            Include genre matching
          </label>
          <div class="range-wrap">
            <span>Genre weight:</span>
            <input type="range" id="genre-weight" min="0" max="0.5" step="0.05" value="0.1" />
            <strong id="genre-weight-val">0.10</strong>
          </div>
        </div>

        <button type="submit" id="submit-btn">Get Recommendations</button>
      </form>
      <div id="status" class="status"></div>
    </div>

    <div class="card hidden" id="results-card">
      <h2 id="results-heading" style="font-size: 1.15rem; margin-bottom: 0.5rem;">Recommendations</h2>
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Title</th>
            <th>Score</th>
            <th>Genres</th>
          </tr>
        </thead>
        <tbody id="results-body"></tbody>
      </table>
    </div>
  </div>

  <script>
    const statusEl = document.getElementById("status");
    const resultsCard = document.getElementById("results-card");
    const resultsBody = document.getElementById("results-body");
    const resultsHeading = document.getElementById("results-heading");
    const submitBtn = document.getElementById("submit-btn");
    const weightInput = document.getElementById("genre-weight");
    const weightVal = document.getElementById("genre-weight-val");

    weightInput.addEventListener("input", () => {
      weightVal.textContent = Number(weightInput.value).toFixed(2);
    });

    fetch("/api/movies")
      .then((r) => r.json())
      .then((data) => {
        const dl = document.getElementById("movies-list");
        dl.innerHTML = data.movies.map((m) => `<option value="${m.replace(/"/g, "&quot;")}"></option>`).join("");
        statusEl.textContent = `Loaded ${data.movies.length} movies ready to search.`;
      })
      .catch(() => {
        statusEl.textContent = "Could not load movie list.";
        statusEl.classList.add("error");
      });

    document.getElementById("rec-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const movie = document.getElementById("movie").value.trim();
      const n = document.getElementById("count").value;
      const similarGenre = document.getElementById("similar-genre").checked;
      const genreWeight = weightInput.value;

      submitBtn.disabled = true;
      submitBtn.textContent = "Computing...";
      statusEl.classList.remove("error");
      statusEl.textContent = "";

      try {
        const params = new URLSearchParams({
          movie,
          n,
          similar_genre: similarGenre ? "1" : "0",
          genre_weight: genreWeight,
        });
        const res = await fetch(`/api/recommend?${params}`);
        const data = await res.json();

        if (!res.ok) {
          resultsCard.classList.add("hidden");
          statusEl.textContent = data.error || "Error computing recommendations.";
          statusEl.classList.add("error");
          return;
        }

        resultsHeading.textContent = `Top ${data.results.length} movies similar to "${data.movie}"`;
        resultsBody.innerHTML = data.results
          .map(
            (r, idx) => `
            <tr>
              <td>${idx + 1}</td>
              <td>${r.title}</td>
              <td class="score">${r.correlation.toFixed(2)}</td>
              <td>${(r.genres || []).map((g) => `<span class="badge">${g}</span>`).join("")}</td>
            </tr>`
          )
          .join("");
        resultsCard.classList.remove("hidden");
      } catch (err) {
        statusEl.textContent = "Request failed. Is the server running?";
        statusEl.classList.add("error");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Get Recommendations";
      }
    });
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/movies":
            self._send_json({"movies": all_movies})
        elif parsed.path == "/api/recommend":
            qs = parse_qs(parsed.query)
            movie = qs.get("movie", [""])[0].strip()
            try:
                n = max(1, min(30, int(qs.get("n", ["10"])[0])))
            except ValueError:
                n = 10
            similar_genre = qs.get("similar_genre", ["1"])[0] == "1"
            try:
                genre_weight = float(qs.get("genre_weight", ["0.1"])[0])
            except ValueError:
                genre_weight = 0.1

            results = recommend(movie, n=n, similar_genre=similar_genre, genre_weight=genre_weight)
            if results is None:
                self._send_json({"error": f'Movie "{movie}" not found. Pick one from the autocomplete list.'}, status=404)
                return
            self._send_json({"movie": movie, "results": results})
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    port = 8080
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Server running at http://localhost:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
