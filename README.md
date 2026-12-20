# AuraLogic — Context-Aware Audio Reasoning (PS-06)

**Team AuraLogic | AICUXORA 2027 IncuX AI Hackathon**

AuraLogic is a hybrid dual-stream audio reasoning system designed for real-world Indian acoustic environments. Unlike traditional `ASR -> LLM` pipelines that drop background cues and collapse overlapping speech, AuraLogic fuses speaker-attributed speech with ambient acoustic event tagging into a shared timeline before reasoning with **Qwen2-Audio-7B-Instruct**.

---

## Problem Statement
Real-world audio in India—such as railway stations, 112/108 emergency calls, and customer support queues—contains:
- **Overlapping code-mixed speech** (Hinglish, Telugu-English)
- **Critical background soundscapes** (train horns, ambulance sirens, temple bells, crowd announcements)
- **Urgent acoustic and emotional cues** lost in text-only transcription

---

## Hybrid Dual-Stream Architecture
1. **Stream A — Speech & Speaker Context**
   - `pyannote/speaker-diarization-3.1` for speaker diarization & overlap detection
   - `openai/whisper-large-v3-turbo` for fast multilingual/code-mixed ASR
   - Prosody & emotion cues
2. **Stream B — Ambient Soundscape**
   - AST / BEATs audio event tagging (sirens, train horns, PA announcements, alarms)
3. **Shared Timeline Fusion Layer**
   - Aligns speaker turns, transcripts, emotions, and ambient events on a single timestamped timeline
4. **Grounded Audio Reasoning**
   - 4-bit quantized `Qwen/Qwen2-Audio-7B-Instruct` producing structured 3-part output:
     1. **Observed Evidence**
     2. **Reasoning Trace**
     3. **Final Answer**

---

## Business Use Cases
- **Emergency Triage (112 / 100 / 108):** Detects background sirens, panic cues, and location announcements during distressed calls.
- **Customer Support QA:** Identifies overlapping agent-customer interruptions and escalation tone.
- **Smart City Transit Monitoring:** Correlates PA announcements, train horns, and crowd surges in real time.

---

## Files Included
- `index.html` — Standalone interactive frontend demo showcasing Baseline (`ASR -> LLM`) vs. AuraLogic (`Dual-Stream`), 3 pre-loaded Indian scenarios, and custom file upload simulation.
- `app.py` — Gradio prototype wiring the dual-stream pipeline (`pyannote.audio 3.1`, `Whisper-large-v3-turbo`, `AST/BEATs`, and `Qwen2-Audio-7B-Instruct`).
- `requirements.txt` — Python dependencies.

---

## Quick Start

### 1. Run the Interactive Web Demo (No GPU required)
Simply open `index.html` in any modern web browser.

### 2. Run the Python / Gradio Backend Prototype
```bash
git clone https://github.com/your-username/auralogic-ps06-audio-reasoning.git
cd auralogic-ps06-audio-reasoning
pip install -r requirements.txt
export HF_TOKEN=your_huggingface_token
python app.py
```

*(Note: Full `Qwen2-Audio-7B-Instruct` inference requires a CUDA GPU such as a free Google Colab T4. Without a GPU, `app.py` automatically runs in structured demo mode.)*

---

## Future Roadmap
- On-device / edge quantization for low-latency mobile triage
- Streaming WebSocket pipeline for live 112/108 call centers
- Expanded regional Indic dialect and code-mix fine-tuning (Telugu, Tamil, Hindi, Bengali)
- Automated multi-channel CCTV + audio fusion for smart transit hubs

---

## License
MIT License — Team AuraLogic
