# ============================================================
# Visara - Hybrid Visual Retriever (100+ Page Scale)
# True Hybrid: CLIP Cosine Recall + Full-Corpus Lexical Scan + MMR Rerank
# ============================================================

import re
from config import TOP_K_RESULTS


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


_META_CACHE = {"count": -1, "metadatas": []}


def _get_cached_metadatas(collection, total_count: int) -> list[dict]:
    if _META_CACHE["count"] != total_count:
        all_docs = collection.get(include=["metadatas"])
        _META_CACHE["count"] = total_count
        _META_CACHE["metadatas"] = all_docs.get("metadatas", [])
    return _META_CACHE["metadatas"]


def _parse_requested_pages(query: str, max_pages: int = 1000) -> set[int]:
    """Accurately parses all ordinal, cardinal, and multi-page requests (e.g. 'page 2 and page 3')."""
    q = query.lower()
    pages: set[int] = set()

    # Direct digits: "page 1", "pg 2", "p. 3", "page #4", "pages 2"
    for m in re.finditer(r"\b(?:pages?|pgs?|p\.?)\s*#?\s*(\d+)\b", q):
        pages.add(int(m.group(1)))

    # Multi-page lists/ranges: "pages 2 and 3", "pages 1, 2 & 3", "pages 1-3"
    for m in re.finditer(r"\bpages?\s+((?:\d+\s*(?:,|and|&|-|to)\s*)+\d+)\b", q):
        expr = m.group(1)
        range_m = re.fullmatch(r"\s*(\d+)\s*(?:-|to)\s*(\d+)\s*", expr)
        if range_m:
            start_p, end_p = int(range_m.group(1)), int(range_m.group(2))
            if 1 <= start_p <= end_p and (end_p - start_p) <= 10:
                pages.update(range(start_p, end_p + 1))
        else:
            for num in re.findall(r"\d+", expr):
                pages.add(int(num))

    # Ordinal digits: "1st page", "2nd page", "3rd page", "4th page"
    for m in re.finditer(r"\b(\d+)(?:st|nd|rd|th)\s+page\b", q):
        pages.add(int(m.group(1)))

    # Ordinal words: "first page", "second page", "third page"
    word_map = {
        "first": 1, "1st": 1, "one": 1,
        "second": 2, "2nd": 2, "two": 2,
        "third": 3, "3rd": 3, "three": 3,
        "fourth": 4, "4th": 4, "four": 4,
        "fifth": 5, "5th": 5, "five": 5,
        "sixth": 6, "6th": 6,
        "seventh": 7, "7th": 7,
        "eighth": 8, "8th": 8,
        "ninth": 9, "9th": 9,
        "tenth": 10, "10th": 10,
    }
    for word, num in word_map.items():
        if re.search(rf"\b{word}\s+page\b", q) or re.search(rf"\bpage\s+{word}\b", q):
            pages.add(num)

    if re.search(r"\b(?:last|final)\s+page\b", q):
        pages.add(max_pages)

    return pages


def retrieve_visual_chunks(query: str, collection, top_k: int = TOP_K_RESULTS) -> list[dict]:
    """
    Fast hybrid 3-stage retrieval for large 100+ page visual documents:
    1. CLIP cosine vector recall (3x candidates)
    2. Cached in-memory lexical + page-number scan
    3. MMR diversity reranking across pages
    """
    total_count = collection.count()
    if total_count == 0:
        return []

    try:
        candidate_k = min(max(top_k * 3, 10), total_count)
        results = collection.query(
            query_texts=[query],
            n_results=candidate_k,
            include=["metadatas", "distances"]
        )

        q_tokens = _tokenize(query)
        requested_pages = _parse_requested_pages(query)

        by_key = {}

        # Stage 1: Visual CLIP candidates
        for i, meta in enumerate(results["metadatas"][0]):
            distance = results["distances"][0][i]
            visual_score = max(0.0, (1.0 - distance) * 100.0)
            src = meta.get("source", "unknown")
            pg = int(meta.get("page", 1))
            key = (src, pg)
            by_key[key] = {
                "image_path": meta.get("image_path", ""),
                "cloud_url": meta.get("cloud_url", ""),
                "source": src,
                "page": pg,
                "total_pages": meta.get("total_pages", 1),
                "visual_score": visual_score,
                "lexical_bonus": 0.0,
                "metadata": meta,
            }

        # Stage 2: Cached in-memory lexical + page-number scan
        if q_tokens or requested_pages:
            for meta in _get_cached_metadatas(collection, total_count):
                src = meta.get("source", "unknown")
                pg = int(meta.get("page", 1))
                page_text = meta.get("page_text", "")
                lex_bonus = 0.0
                if q_tokens and page_text:
                    p_tokens = _tokenize(page_text)
                    if p_tokens:
                        overlap = len(q_tokens & p_tokens) / len(q_tokens)
                        if overlap > 0:
                            lex_bonus = overlap * 60.0

                # Massive priority boost if this is an explicitly requested page
                if pg in requested_pages:
                    lex_bonus += 200.0

                if lex_bonus > 0:
                    key = (src, pg)
                    if key not in by_key:
                        by_key[key] = {
                            "image_path": meta.get("image_path", ""),
                            "cloud_url": meta.get("cloud_url", ""),
                            "source": src,
                            "page": pg,
                            "total_pages": meta.get("total_pages", 1),
                            "visual_score": 50.0,
                            "lexical_bonus": lex_bonus,
                            "metadata": meta,
                        }
                    else:
                        by_key[key]["lexical_bonus"] = max(by_key[key]["lexical_bonus"], lex_bonus)

        candidates = []
        for item in by_key.values():
            combined_score = round(min(99.9, item["visual_score"] + item["lexical_bonus"]), 1)
            candidates.append({
                "image_path": item["image_path"],
                "cloud_url": item["cloud_url"],
                "source": item["source"],
                "page": item["page"],
                "total_pages": item["total_pages"],
                "score": combined_score,
                "visual_score": round(item["visual_score"], 1),
                "metadata": item["metadata"],
            })

        # If specific pages were asked (e.g. "page 3" or "page 2 and page 3"), enforce them strictly
        if requested_pages:
            # Optional source-name filter if the user named a document (e.g. "aerospace", "owl")
            q_words = {w for w in _tokenize(query) if w not in {"page", "pages", "manual", "diagram", "compare", "what", "shown", "the", "and", "from"}}
            if q_words:
                source_matched = [
                    c for c in candidates
                    if any(w in c["source"].lower() for w in q_words)
                ]
                if source_matched:
                    candidates = source_matched

            candidates.sort(key=lambda x: (x["page"] in requested_pages, x["score"]), reverse=True)
            target_matches = [c for c in candidates if c["page"] in requested_pages]
            if target_matches:
                limit = max(top_k, len(requested_pages) * 2)
                return target_matches[:limit]
            # Strict mode: NEVER fall back to Page 1 when explicitly requested page(s) do not exist
            return []
        else:
            candidates.sort(key=lambda x: x["score"], reverse=True)

        # Stage 3: MMR Diversity Reranking (lambda = 0.78)
        selected = []
        pool = candidates.copy()
        lam = 0.78
        while pool and len(selected) < top_k:
            if not selected:
                selected.append(pool.pop(0))
                continue

            best_idx = 0
            best_mmr = -1e9
            for idx, cand in enumerate(pool):
                max_sim = 0.0
                for sel in selected:
                    if sel["source"] == cand["source"]:
                        page_dist = abs(sel["page"] - cand["page"])
                        sim = 1.0 / (1.0 + page_dist)
                        if sim > max_sim:
                            max_sim = sim
                mmr_score = lam * (cand["score"] / 100.0) - (1.0 - lam) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(pool.pop(best_idx))

        return selected

    except Exception as e:
        print(f"[Retriever Error]: {e}")
        return []


def format_citation_text(chunk: dict) -> str:
    """Format a retrieval chunk into a readable citation string."""
    return (
        f"{chunk['source']} · Page {chunk['page']}/{chunk['total_pages']} "
        f"· Match: {chunk['score']}%"
    )
