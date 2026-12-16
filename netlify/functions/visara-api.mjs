import fs from "node:fs";
import path from "node:path";

const PAGES_CATALOG = [
  {
    source: "AeroSpace_Propulsion_Technical_Manual",
    page: 1,
    total_pages: 3,
    tag: "Schematic",
    local_file: "AeroSpace_Propulsion_Technical_Manual_page_0001.jpg",
    image_url: "/assets/pages/AeroSpace_Propulsion_Technical_Manual_page_0001.jpg",
    keywords: [
      "aerospace", "propulsion", "manual", "figure 1", "cryogenic", "cooling",
      "loop", "combustion", "chamber", "regenerative", "methane", "turbopump",
      "relief", "valve", "prv-04", "3200", "120 bar", "45 kg/s", "schematic"
    ],
  },
  {
    source: "AeroSpace_Propulsion_Technical_Manual",
    page: 2,
    total_pages: 3,
    tag: "Schematic",
    local_file: "AeroSpace_Propulsion_Technical_Manual_page_0002.jpg",
    image_url: "/assets/pages/AeroSpace_Propulsion_Technical_Manual_page_0002.jpg",
    keywords: [
      "aerospace", "propulsion", "manual", "figure 2", "avionics", "power",
      "distribution", "sensor", "interfacing", "telemetry", "circuit", "mcu",
      "pinout", "wiring", "schematic", "2.0"
    ],
  },
  {
    source: "AeroSpace_Propulsion_Technical_Manual",
    page: 3,
    total_pages: 3,
    tag: "Blueprint",
    local_file: "AeroSpace_Propulsion_Technical_Manual_page_0003.jpg",
    image_url: "/assets/pages/AeroSpace_Propulsion_Technical_Manual_page_0003.jpg",
    keywords: [
      "aerospace", "propulsion", "manual", "figure 3", "turbopump", "dynamic",
      "operating", "envelope", "pressure", "flow", "rate", "cavitation",
      "safe zone", "blueprint", "graph", "chart", "3.0", "140 bar"
    ],
  },
  {
    source: "The_Clockwork_Owl_Story",
    page: 1,
    total_pages: 3,
    tag: "Story Art",
    local_file: "The_Clockwork_Owl_Story_page_0001.jpg",
    image_url: "/assets/pages/The_Clockwork_Owl_Story_page_0001.jpg",
    keywords: [
      "clockwork", "owl", "story", "storybook", "amber", "eyes", "brass",
      "gears", "branch", "oak", "forest", "illustration", "art"
    ],
  },
  {
    source: "The_Clockwork_Owl_Story",
    page: 2,
    total_pages: 3,
    tag: "Story Art",
    local_file: "The_Clockwork_Owl_Story_page_0002.jpg",
    image_url: "/assets/pages/The_Clockwork_Owl_Story_page_0002.jpg",
    keywords: [
      "clockwork", "owl", "story", "lighthouse", "ocean", "waves", "storm",
      "coast", "cliff", "illustration", "art"
    ],
  },
  {
    source: "The_Clockwork_Owl_Story",
    page: 3,
    total_pages: 3,
    tag: "Table",
    local_file: "The_Clockwork_Owl_Story_page_0003.jpg",
    image_url: "/assets/pages/The_Clockwork_Owl_Story_page_0003.jpg",
    keywords: [
      "clockwork", "owl", "story", "workshop", "table", "gears", "ending",
      "illustration", "art"
    ],
  },
];

function getEnv(name, fallback = "") {
  try {
    if (typeof Netlify !== "undefined" && Netlify.env) {
      const v = Netlify.env.get(name);
      if (v) return v;
    }
  } catch {}
  return process.env[name] || fallback;
}

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function parseRequestedPages(query) {
  const q = query.toLowerCase();
  const pages = new Set();

  for (const m of q.matchAll(/\b(?:pages?|pgs?|p\.?)\s*#?\s*(\d+)\b/g)) {
    pages.add(parseInt(m[1], 10));
  }
  for (const m of q.matchAll(/\bpages?\s+((?:\d+\s*(?:,|and|&|-|to)\s*)+\d+)\b/g)) {
    const expr = m[1];
    const rangeM = expr.match(/^\s*(\d+)\s*(?:-|to)\s*(\d+)\s*$/);
    if (rangeM) {
      const a = parseInt(rangeM[1], 10);
      const b = parseInt(rangeM[2], 10);
      if (a >= 1 && b >= a && b - a <= 10) {
        for (let p = a; p <= b; p++) pages.add(p);
      }
    } else {
      for (const n of expr.matchAll(/\d+/g)) pages.add(parseInt(n[0], 10));
    }
  }
  for (const m of q.matchAll(/\b(\d+)(?:st|nd|rd|th)\s+page\b/g)) {
    pages.add(parseInt(m[1], 10));
  }
  const wordMap = {
    first: 1, one: 1, second: 2, two: 2, third: 3, three: 3, fourth: 4, four: 4,
  };
  for (const [w, num] of Object.entries(wordMap)) {
    if (new RegExp(`\\b${w}\\s+page\\b`).test(q) || new RegExp(`\\bpage\\s+${w}\\b`).test(q)) {
      pages.add(num);
    }
  }
  return pages;
}

function retrievePages(query, topK = 3, excludedSources = []) {
  const qLower = query.toLowerCase();
  const tokens = (qLower.match(/[a-z0-9-]+/g) || []).filter((t) => t.length > 2);
  const requestedPages = parseRequestedPages(query);
  const excludedSet = new Set(excludedSources || []);

  // Determine source bias if user mentions aerospace/manual or owl/story
  const wantsAero = /aerospace|propulsion|cryogenic|avionics|turbopump|manual|schematic|blueprint|circuit/.test(qLower);
  const wantsOwl = /owl|clockwork|story|lighthouse/.test(qLower);

  let pool = PAGES_CATALOG.filter((item) => !excludedSet.has(item.source)).map((item) => {
    let score = 72.0;
    for (const kw of item.keywords) {
      if (qLower.includes(kw)) score += 14.0;
    }
    for (const tok of tokens) {
      if (item.keywords.some((k) => k.includes(tok))) score += 6.0;
    }
    if (wantsAero && item.source.includes("AeroSpace")) score += 25.0;
    if (wantsOwl && item.source.includes("Clockwork_Owl")) score += 25.0;
    if (requestedPages.has(item.page)) score += 200.0;
    return { ...item, score: Number(Math.min(99.9, score).toFixed(1)) };
  });

  if (requestedPages.size > 0) {
    if (wantsAero && !wantsOwl) {
      pool = pool.filter((p) => p.source.includes("AeroSpace"));
    } else if (wantsOwl && !wantsAero) {
      pool = pool.filter((p) => p.source.includes("Clockwork_Owl"));
    }
    const matches = pool
      .filter((p) => requestedPages.has(p.page))
      .sort((a, b) => b.score - a.score);
    return matches.slice(0, Math.max(topK, requestedPages.size * 2));
  }

  pool.sort((a, b) => b.score - a.score);
  return pool.slice(0, topK);
}

async function loadChunkBase64DataUrl(chunk) {
  if (chunk.data_url && chunk.data_url.startsWith("data:image/")) {
    return chunk.data_url;
  }
  if (chunk.image_url && chunk.image_url.startsWith("data:image/")) {
    return chunk.image_url;
  }
  if (chunk.local_file) {
    const candidates = [
      path.join(process.cwd(), "frontend", "assets", "pages", chunk.local_file),
      path.join("/var/task", "frontend", "assets", "pages", chunk.local_file),
    ];
    for (const p of candidates) {
      try {
        if (fs.existsSync(p)) {
          const b64 = fs.readFileSync(p).toString("base64");
          return `data:image/jpeg;base64,${b64}`;
        }
      } catch {}
    }
  }
  const url = chunk.image_url.startsWith("http")
    ? chunk.image_url
    : `https://visara-ai.netlify.app${chunk.image_url}`;
  const resp = await fetch(url, { signal: AbortSignal.timeout(7000) });
  if (!resp.ok) throw new Error(`Image fetch failed (${resp.status})`);
  const arrBuf = await resp.arrayBuffer();
  return `data:image/jpeg;base64,${Buffer.from(arrBuf).toString("base64")}`;
}

async function callOpenRouterVision(query, chunks, requestedModel, mode) {
  const primaryKey = getEnv("OPENROUTER_API_KEY").trim();
  const gemmaKey = getEnv("OPENROUTER_API_KEY_GEMMA", primaryKey).trim();
  const perplexityKey = getEnv("OPENROUTER_API_KEY_PERPLEXITY", primaryKey).trim();
  const heygenKey = getEnv("OPENROUTER_API_KEY_HEYGEN", primaryKey).trim();
  const baseUrl = "https://openrouter.ai/api/v1";

  const citationsText = chunks
    .map((c) => `- Page ${c.page} of ${c.total_pages} in '${c.source}' (Match: ${c.score}%)`)
    .join("\n");

  const systemPrompt =
    "You are Visara, an expert multimodal AI assistant specialized in analyzing visual documents, engineering diagrams, scientific charts, and technical schematics. Always base answers strictly on the provided visual evidence, cite the exact page numbers, and never invent unseen details.";

  const dataUrls = await Promise.all(
    chunks.slice(0, 2).map((c) => loadChunkBase64DataUrl(c))
  );

  const userContent = [
    {
      type: "text",
      text:
        `The following visual evidence has been retrieved from the knowledge base:\n${citationsText}\n\n` +
        `Mode: ${mode || "Auto"}\n` +
        `User Question: ${query}\n\n` +
        `Analyze ONLY the exact page image(s) provided and answer with specific visual references.`,
    },
    ...dataUrls.map((dataUrl) => ({
      type: "image_url",
      image_url: { url: dataUrl },
    })),
  ];

  const attempts = [];
  if (requestedModel === "perplexity-vision") {
    attempts.push(["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", perplexityKey]);
    attempts.push(["nvidia/nemotron-3.5-super-vl:free", perplexityKey]);
  } else if (requestedModel === "heygen-vision") {
    attempts.push(["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", heygenKey]);
    attempts.push(["google/gemma-4-31b-it:free", heygenKey]);
  } else if (requestedModel) {
    const k = requestedModel.toLowerCase().includes("gemma") ? gemmaKey : primaryKey;
    attempts.push([requestedModel, k]);
  }
  for (const [m, k] of [
    ["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", primaryKey],
    ["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", perplexityKey],
    ["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", heygenKey],
    ["nvidia/nemotron-3.5-super-vl:free", primaryKey],
    ["google/gemma-4-31b-it:free", gemmaKey],
  ]) {
    if (k && !attempts.some(([am, ak]) => am === m && ak === k)) attempts.push([m, k]);
  }

  let lastErr = "No API key configured";
  for (const [modelId, apiKey] of attempts) {
    if (!apiKey) continue;
    try {
      const resp = await fetch(`${baseUrl}/chat/completions`, {
        method: "POST",
        signal: AbortSignal.timeout(8000),
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
          "HTTP-Referer": "https://visara-ai-rag.netlify.app",
          "X-Title": "Visara Multimodal RAG",
        },
        body: JSON.stringify({
          model: modelId,
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userContent },
          ],
          max_tokens: 1200,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        lastErr = data?.error?.message || `HTTP ${resp.status}`;
        continue;
      }
      const msg = data?.choices?.[0]?.message;
      const text = (msg?.content || msg?.reasoning || "").trim();
      if (text) return { text, modelUsed: modelId };
      lastErr = `Empty response from ${modelId}`;
    } catch (e) {
      const cause = e.cause ? (e.cause.message || e.cause.code || String(e.cause)) : "";
      lastErr = cause ? `${e.message} (${cause})` : e.message;
    }
  }
  throw new Error(lastErr);
}

export default async (req) => {
  const url = new URL(req.url);
  const path = url.pathname;
  const method = req.method.toUpperCase();

  // 1. Health & Load Telemetry
  if (path === "/health") {
    return jsonResp({
      status: "online",
      app: "Visara",
      version: "v1.0.0",
      student: "Md Ibrahim (CU23BCA0035A)",
      supabase_connected: Boolean(getEnv("SUPABASE_URL")),
      indexed_documents: 2,
      runtime: "netlify-serverless",
    });
  }

  if (path === "/api/v1/system/load") {
    return jsonResp({
      status: "Optimal",
      active_workers: 0,
      max_capacity: 2,
      load_percentage: 0,
      crash_guard_active: true,
    });
  }

  // 2. Documents & Filmstrip
  if (path === "/api/v1/workspaces/documents" || path === "/api/v1/documents") {
    return jsonResp({
      count: 2,
      documents: [
        { source: "AeroSpace_Propulsion_Technical_Manual", pages: 3 },
        { source: "The_Clockwork_Owl_Story", pages: 3 },
      ],
    });
  }

  if (path === "/api/v1/workspaces/filmstrip") {
    return jsonResp({ pages: PAGES_CATALOG });
  }

  // 3. Chat History (Supabase REST)
  if (path === "/api/v1/chat/history") {
    const sbUrl = getEnv("SUPABASE_URL").replace(/\/$/, "");
    const sbKey = getEnv("SUPABASE_SERVICE_ROLE_KEY") || getEnv("SUPABASE_KEY");
    const sessionId = url.searchParams.get("session_id") || "default";

    if (method === "GET") {
      if (!sbUrl || !sbKey) return jsonResp({ supabase_connected: false, messages: [] });
      try {
        const r = await fetch(
          `${sbUrl}/rest/v1/visara_chat_history?session_id=eq.${encodeURIComponent(sessionId)}&order=created_at.asc&limit=50`,
          { headers: { apikey: sbKey, Authorization: `Bearer ${sbKey}` } }
        );
        const rows = r.ok ? await r.json() : [];
        return jsonResp({ supabase_connected: true, messages: Array.isArray(rows) ? rows : [] });
      } catch {
        return jsonResp({ supabase_connected: true, messages: [] });
      }
    }
    if (method === "DELETE") {
      if (sbUrl && sbKey) {
        await fetch(
          `${sbUrl}/rest/v1/visara_chat_history?session_id=eq.${encodeURIComponent(sessionId)}`,
          { method: "DELETE", headers: { apikey: sbKey, Authorization: `Bearer ${sbKey}` } }
        ).catch(() => {});
      }
      return jsonResp({ cleared: true });
    }
  }

  // 4. Visual Search
  if (path === "/api/v1/retrieval/search" && method === "POST") {
    const body = await req.json().catch(() => ({}));
    const t0 = Date.now();
    const results = retrievePages(body.query || "", body.top_k || 3);
    return jsonResp({
      query: body.query || "",
      retrieval_ms: Date.now() - t0,
      total_results: results.length,
      results,
    });
  }

  // 5. Chat Completions
  if (path === "/api/v1/chat/completions" && method === "POST") {
    const body = await req.json().catch(() => ({}));
    const query = (body.query || "").trim();
    if (!query) return jsonResp({ detail: "Query cannot be empty." }, 400);

    const t0 = Date.now();
    const qClean = query.toLowerCase().replace(/[^a-z0-9\s]/g, "").trim();
    const isGreeting = /^(hi|hii+|hello|hey|heyy+|good\s*(morning|afternoon|evening)|how\s*are\s*you|whats\s*up|sup|yo|namaste|thanks|thank\s*you|ok|okay|cool|nice|who\s*are\s*you|help)$/.test(qClean);
    if (isGreeting) {
      const customNames = Array.isArray(body.custom_chunks) && body.custom_chunks.length > 0
        ? [...new Set(body.custom_chunks.map((c) => c.source))].join(", ")
        : "";
      const loadedNote = customNames
        ? `I see you have **${customNames}** ready.`
        : `I currently have **AeroSpace_Propulsion_Technical_Manual** (3 pages) and **The_Clockwork_Owl_Story** (3 pages) loaded, or you can click **+** to upload your own PDF.`;
      const reply = /^(thanks|thank\s*you)/.test(qClean)
        ? "You're very welcome! Feel free to ask anything else about your diagrams, schematics, or uploaded PDFs."
        : `Hello! I'm **Visara**, your visual document assistant. ${loadedNote}\n\nWhat would you like to explore or summarize today?`;
      return jsonResp({
        answer: reply,
        citations: [],
        retrieval_ms: 0,
        generation_ms: 0,
        total_ms: Date.now() - t0,
        model_used: body.model || "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
      });
    }

    const customChunks = Array.isArray(body.custom_chunks) && body.custom_chunks.length > 0 ? body.custom_chunks : null;
    const excluded = Array.isArray(body.excluded_sources) ? body.excluded_sources : [];
    const chunks = customChunks || retrievePages(query, body.top_k || 3, excluded);
    const retrievalMs = Date.now() - t0;

    if (!chunks.length) {
      return jsonResp({
        answer:
          "The requested page was not found in the indexed documents (each sample manual has 3 pages). Please ask about pages 1–3 or upload a PDF using +.",
        citations: [],
        retrieval_ms: retrievalMs,
        generation_ms: 0,
        total_ms: retrievalMs,
        model_used: body.model || "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
      });
    }

    const genStart = Date.now();
    try {
      const { text, modelUsed } = await callOpenRouterVision(query, chunks, body.model, body.mode);
      const genMs = Date.now() - genStart;
      return jsonResp({
        answer: text,
        citations: chunks.map((c) => ({
          source: c.source,
          page: c.page,
          score: c.score || 99.0,
          image_url: c.image_url || c.data_url,
        })),
        retrieval_ms: retrievalMs,
        generation_ms: genMs,
        total_ms: Date.now() - t0,
        model_used: modelUsed,
      });
    } catch (e) {
      return jsonResp({ detail: `Vision generation error: ${e.message}` }, 502);
    }
  }

  // 6. Document delete endpoints (client manages custom docs; sample docs acknowledged cleanly)
  if (path.startsWith("/api/v1/workspaces/documents/") && method === "DELETE") {
    return jsonResp({ status: "success", deleted: true });
  }
  if (path === "/api/v1/workspaces/clear" && method === "DELETE") {
    return jsonResp({ message: "Workspace cleared" });
  }

  return jsonResp({ detail: `Route ${method} ${path} not available in cloud serverless mode.` }, 404);
};

