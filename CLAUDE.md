# Project: Maruti Suzuki voice support agent (interview demo)

## Goal
A real-time voice agent in a web app. Users open the page, press a mic button and talk.
Scenarios: book test drive, book vehicle service, troubleshoot common issues, answer FAQs.
All data (FAQ, dealers, troubleshooting) is SAMPLE data we write ourselves.

## Stack (do not swap without asking)
- Python 3.11+, FastAPI + uvicorn, WebSocket transport (no WebRTC)
- Pipecat (pipecat-ai) pipeline: Silero VAD -> STT -> LLM -> TTS
- STT: Groq Whisper-large-v3-turbo. Fallback: faster-whisper (local)
- LLM: Gemini 3.5 Flash-Lite, fallback Groq Qwen 3.8 27B (its free plan allows only about 2 requests a minute), fallback Ollama qwen2.5:3b (local)
- TTS: Piper (local, open source)
- RAG: fastembed + numpy cosine similarity over data/faq.md (no vector DB)
- Storage: sqlite3. Validation: pydantic. Secrets: python-dotenv (.env, never committed)
- Frontend: single plain HTML/JS page in web/

## Agent rules
- English only, Indian English, short spoken sentences, no markdown or lists in replies.
- Bookings ONLY via tool calls. Never claim a booking exists without a tool result.
- Confirm all details back to the user before committing a booking.
- FAQ answers must come from search_faq results. If not found, say so and offer a human callback.
- Spell back registration numbers and phone numbers to confirm.

## Working style
- Build in small slices. After each slice: run it, tell me how to verify it, then commit.
- Explain what you wrote in simple terms. I need to defend every part in an interview.
- Keep files small and commented where logic is non-obvious.
- Before using any Pipecat class, check the installed version's actual API instead of guessing.
