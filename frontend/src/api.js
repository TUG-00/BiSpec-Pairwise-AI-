const BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000/api/v1"
).replace(/\/$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {})
    }
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail =
      data.detail || data.message || "API request failed";

    throw new Error(
      typeof detail === "string"
        ? detail
        : JSON.stringify(detail)
    );
  }

  return data;
}

function extractList(data, keys = []) {
  if (Array.isArray(data)) return data;

  for (const key of keys) {
    if (Array.isArray(data?.[key])) {
      return data[key];
    }
  }

  return [];
}

const api = {
  // API health
  getCancers() {
    return request("/cancers");
  },

  // Cancer information
  getCancerSummary(cancer) {
    return request(`/cancers/${cancer}/summary`);
  },

  // All evaluated pairs
  async getPairs(cancer) {
    const data = await request(`/cancers/${cancer}/pairs`);

    return extractList(data, [
      "pairs",
      "results",
      "data",
      "items"
    ]);
  },

  // Top 20 ranked pairs
  async getTop20(cancer) {
    const data = await request(`/cancers/${cancer}/top20`);

    return extractList(data, [
      "pairs",
      "results",
      "data",
      "top20"
    ]);
  },

  // Available targets
  async getTargets(cancer) {
    const data = await request(
      `/targets?cancer=${encodeURIComponent(cancer)}`
    );

    return extractList(data, ["targets", "data"]);
  },

  // Evaluate a selected pair
  comparePair(cancer, target_1, target_2) {
    return request("/compare", {
      method: "POST",
      body: JSON.stringify({
        cancer,
        target_1,
        target_2
      })
    });
  },

  // Retrieve biological evidence
  getEvidence(cancer, target_1, target_2) {
    return request(
      `/evidence/${encodeURIComponent(cancer)}/${encodeURIComponent(target_1)}/${encodeURIComponent(target_2)}`
    );
  },

  // GPT + RAG interpretation
  interpretPair(cancer, target_a, target_b) {
    return request("/interpret/", {
      method: "POST",
      body: JSON.stringify({
        cancer,
        target_a,
        target_b
      })
    });
  },

  // Health check
  async checkConnection() {
    return request("/cancers");
  }
};

export { api };
export default api;