---
language: es
license: apache-2.0
base_model: facebook/wav2vec2-xls-r-300m
tags: [wav2vec2, asr, lora, common-voice]
---

# wav2vec2 (XLS-R) afinado en español (Common Voice + LoRA)

- Dataset: fixie-ai/common_voice_17_0 (es), ~30.0 h
- Épocas: 3.0 | WER: 44.36 % | CER: 10.97 % (validación ~0.5 h)
- Gráfica del entrenamiento: wer_cer.png en esta misma carpeta

## Uso

```python
from transformers import pipeline
pipe = pipeline("automatic-speech-recognition", model="/content/drive/MyDrive/whisper_es/modelo_wav2vec2")
print(pipe("audio.wav")["text"])
```
