# Resultados de evaluación con 50 audios espontáneos en español

## Conjunto de datos

- Nombre: Mozilla Common Voice Spontaneous Speech 5.0 – Spanish.
- Identificador de Mozilla Data Collective (MDC): `cmu5mahm600samh07ev5pfvdb`.
- Clips evaluados: 50.
- Duración total del audio: 571,0 segundos.
- Duración considerada para los tiempos de transcripción: 564,6 segundos.
- Idioma: español.

Los archivos de audio y las transcripciones de referencia no se incluyen en este repositorio. Para reproducir la evaluación, deben obtenerse desde Mozilla Data Collective, respetando sus condiciones de acceso y distribución.

## Configuración de evaluación

- Dispositivo: CPU.
- Filtros anti-alucinación: activados.
- Modelos: Whisper y Wav2Vec2.
- Métricas: WER, CER y RTF.
- Número de clips: 50 por modelo.

## Resultados

| Modelo | WER (corpus) | CER (corpus) | RTF | Velocidad |
|---|---:|---:|---:|---:|
| Whisper | 19,09 % | 8,79 % | 0,82 | 1,22× |
| Wav2Vec2 | 63,75 % | 19,92 % | 0,56 | 1,80× |

## Resultados adicionales de Whisper

- WER medio por clip: 27,71 %.
- Mediana del WER por clip: 25,00 %.
- Percentil 95 del WER por clip: 75,00 %.
- CER medio: 12,73 %.
- Tiempo de transcripción: 461,6 segundos.
- Tiempo de carga del modelo: 28,2 segundos, contabilizado por separado.
- Errores de decodificación: 0.

## Interpretación

En esta evaluación, Whisper obtuvo menores tasas de error WER y CER, mientras que Wav2Vec2 presentó un menor RTF. Ambos modelos procesaron los 50 clips evaluados.

Un RTF inferior a 1 indica que el tiempo de procesamiento fue menor que la duración del audio.
