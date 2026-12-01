# ============================================================
# Visara - LLM Client (OpenRouter Free Vision Models)
# Sends retrieved images + user query to Vision LLM
# ============================================================

import base64
import re
from openai import OpenAI
from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, VISION_MODEL
try:
    from config import OPENROUTER_API_KEY_GEMMA
except ImportError:
    OPENROUTER_API_KEY_GEMMA = OPENROUTER_API_KEY
from ingestion import image_to_base64

SYSTEM_PROMPT = """You are Visara, an expert multimodal AI assistant specialized in analyzing 
visual documents, engineering diagrams, scientific charts, medical images, and technical schematics.

Your core principles:
1. GROUNDED: Always base your answers strictly on the visual evidence provided to you.
2. PRECISE: Reference specific elements you can SEE in the image (labels, arrows, text, diagrams).
3. STRUCTURED: Use clear headings, bullet points, and bold for key terms.
4. HONEST: If you cannot see something clearly, say so rather than guessing.
5. CITATIONS: Always mention which image/figure/page your answer is based on.

When asked to analyze an image:
- Describe what you see in the diagram first.
- Then answer the specific question asked.
- End with a "Key Findings" summary section.
"""


def get_client(api_key: str = None) -> OpenAI:
    """Initialize the OpenRouter-compatible OpenAI client."""
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key or OPENROUTER_API_KEY,
        default_headers={
            "HTTP-Referer": "https://visara-rag.app",
            "X-Title": "Visara Multimodal RAG"
        }
    )


MODE_INSTRUCTIONS = {
    "Auto": "Auto-detect user intent from the query (OCR text extraction, concise brief, or detailed visual breakdown).",
    "Concise": "Keep your answer brief and direct (2-4 sentences) while still citing exact visual details.",
    "Detailed": "Provide a structured visual breakdown, answer the question thoroughly, and end with Key Findings.",
    "Visual OCR": "Extract and transcribe all visible labels, text, numbers, callouts, and annotations from the image(s) before answering."
}


def build_messages(query: str, image_paths: list[str], citations: list[str], mode: str = "Auto") -> list[dict]:
    """
    Build the message payload with query + multiple retrieved images and auto intent detection.
    """
    citation_text = "\n".join([f"- {c}" for c in citations])
    q_lower = query.lower()

    # Dynamic Intent Detection for "Auto" mode
    if mode == "Auto" or not mode:
        if any(w in q_lower for w in ["text", "ocr", "read", "transcribe", "words", "what is written", "what does it say", "labels", "table"]):
            mode_hint = "Auto-detected Intent (Visual OCR): Extract and accurately transcribe all visible text, headings, labels, and table values from the provided image(s), then explain what they mean."
        elif re.search(r"\b(?:page|pg|p\.?)\s*#?\s*\d+\b", q_lower) or any(w in q_lower for w in ["1st page", "first page", "2nd page", "second page", "3rd page", "last page", "what is in"]):
            mode_hint = "Auto-detected Intent (Page Inspector): The user is asking strictly about specific page(s). Break down ONLY the exact page(s) provided in the visual evidence. Do not reference or mix in content from any other page."
        elif any(w in q_lower for w in ["short", "brief", "summarize", "summary", "tldr", "quick", "in 2 lines", "few words"]):
            mode_hint = "Auto-detected Intent (Concise): Provide a sharp, direct answer in 2-3 sentences referencing the visual diagram."
        else:
            mode_hint = "Auto-detected Intent (Detailed Analysis): Provide a thorough, structured visual breakdown of the diagrams, components, and key findings."
    else:
        mode_hint = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["Detailed"])

    text_prompt = (
        f"The following visual evidence has been retrieved from the knowledge base:\n"
        f"{citation_text}\n\n"
        f"Execution Directive: {mode_hint}\n"
        f"User Question: {query}\n\n"
        f"Please analyze the provided image(s) and answer the question with specific "
        f"references to what you can observe visually."
    )

    # Build content list: text + images
    content = [{"type": "text", "text": text_prompt}]
    
    for img_path in image_paths[:4]:  # Send up to 4 matched images for multi-page comparisons
        try:
            b64 = image_to_base64(img_path)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        except Exception as e:
            print(f"[LLM Client] Could not load image {img_path}: {e}")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content}
    ]


def query_vision_llm(query: str, chunks: list[dict], stream: bool = True, model: str = None, mode: str = "Detailed"):
    """
    Main entry point: given a user query and retrieved visual chunks,
    call the OpenRouter Vision LLM and stream the response.

    Yields text tokens if stream=True, else returns full response string.
    """
    if not chunks:
        yield "No relevant visual content found in the knowledge base. Please upload documents first."
        return

    active_model = model or VISION_MODEL
    selected_key = OPENROUTER_API_KEY_GEMMA if "gemma" in active_model.lower() else OPENROUTER_API_KEY
    image_paths = [c["image_path"] for c in chunks if c.get("image_path")]
    citations = [
        f"Page {c['page']} of {c.get('total_pages', '?')} in '{c['source']}' (Match: {c['score']}%)"
        for c in chunks
    ]

    messages = build_messages(query, image_paths, citations, mode=mode)

    # Build robust multi-model fallback chain across OpenRouter keys
    attempts = [(active_model, selected_key)]
    for fb_model, fb_key in [
        ("nvidia/nemotron-3.5-super-vl:free", OPENROUTER_API_KEY),
        ("google/gemma-4-31b-it:free", OPENROUTER_API_KEY_GEMMA),
        ("google/gemma-4-26b-a4b-it:free", OPENROUTER_API_KEY_GEMMA),
        ("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", OPENROUTER_API_KEY),
        ("inclusionai/ling-3.2-flash:free", OPENROUTER_API_KEY)
    ]:
        if all(m != fb_model for m, _ in attempts):
            attempts.append((fb_model, fb_key))

    last_err = None
    for try_model, try_key in attempts:
        try:
            client = get_client(try_key)
            if stream:
                response = client.chat.completions.create(
                    model=try_model,
                    messages=messages,
                    stream=True,
                    max_tokens=1400
                )
                got_any = False
                for chunk in response:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta:
                        content_piece = delta.content or getattr(delta, "reasoning", None)
                        if content_piece:
                            got_any = True
                            yield content_piece
                if got_any:
                    return
                raise ValueError(f"Empty stream from {try_model}")
            else:
                response = client.chat.completions.create(
                    model=try_model,
                    messages=messages,
                    stream=False,
                    max_tokens=1400
                )
                msg = response.choices[0].message if response.choices else None
                text = (msg.content if msg else None) or getattr(msg, "reasoning", "") or ""
                if text.strip():
                    yield text
                    return
                raise ValueError(f"Empty content from {try_model}")
        except Exception as e:
            last_err = e
            continue

    yield f"Unable to generate a response right now ({str(last_err)}). Please try again."
