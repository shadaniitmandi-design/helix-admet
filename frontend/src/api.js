const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {})
    },
    ...options
  });

  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `Request failed with ${response.status}`);
  }

  return response.json();
}

export function predictAdmet(smiles) {
  return request("/api/predict", {
    method: "POST",
    body: JSON.stringify({ smiles })
  });
}

export function fetchExamples() {
  return request("/api/examples");
}

export function fetchMetrics() {
  return request("/api/metrics");
}
