---
language: es
license: apache-2.0
base_model: openai/whisper-small
tags: [whisper, asr, lora, common-voice]
---

# Whisper-small afinado en español (Common Voice + LoRA)

- Dataset: fixie-ai/common_voice_17_0 (es), ~30.0 h
- Épocas: 3.0 | WER en validación (~0.5 h): 7.87 %

## Uso

```python
from transformers import pipeline
pipe = pipeline("automatic-speech-recognition", model="/content/drive/MyDrive/whisper_es/modelo", chunk_length_s=30)
print(pipe("audio.wav")["text"])
```
