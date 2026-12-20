# AuraLogic — Context-Aware Audio Reasoning (PS-06)

**Team AuraLogic | AICUXORA 2027 IncuX AI Hackathon**

## Project Overview
AuraLogic is a hybrid dual-stream audio reasoning system built for real-world Indian acoustic environments. Traditional `ASR -> LLM` pipelines collapse overlapping speech and drop background cues. AuraLogic separates speech context from ambient soundscapes on a shared timeline before passing them to 4-bit quantized **Qwen2-Audio-7B-Instruct** for grounded 3-part reasoning:
1. **Observed Evidence**
2. **Reasoning Trace**
3. **Final Answer**

It handles code-mixed Hinglish / Telugu-English overlaps alongside critical ambient events (train horns, ambulance sirens, PA announcements) for use cases including **112/100/108 emergency triage**, **customer support call QA**, and **smart city transit monitoring**.

## Repository Structure
- `README.md` — Project overview, architecture summary, setup guide, and roadmap.
- `server.py` — Live FastAPI backend exposing `/analyze`, `/health`, and interactive `/docs` (Swagger UI), serving `index.html` and extracting real WAV audio metrics (duration, sample rate, RMS energy spikes).
- `index.html` — Interactive frontend demo (Baseline vs. AuraLogic toggle, 3 pre-loaded Indian scenarios, smart follow-up Q&A, and live FastAPI backend integration with automatic fallback).
- `app.py` — Gradio prototype implementing the dual-stream pipeline (`pyannote.audio 3.1`, `Whisper-large-v3-turbo`, `AST/BEATs`, and `Qwen2-Audio-7B-Instruct`) with automatic fallback demo mode.
- `requirements.txt` — Python dependencies for local or Google Colab execution.

## Quick Start

### Option 1: Run Full Stack (Frontend + FastAPI Backend)
```bash
git clone [https://github.com/](https://github.com/)<your-github-username>/auralogic-ps06-audio-reasoning.git
cd auralogic-ps06-audio-reasoning
pip install fastapi uvicorn python-multipart
python server.py
