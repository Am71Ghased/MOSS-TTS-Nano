# Persian frontend model investigation

No model in this note was trained or fine-tuned by this work.

## Ezafe

[`abreza/persian-ezafe-albert`](https://huggingface.co/abreza/persian-ezafe-albert) is an 11.1M-parameter ALBERT token classifier with a quantized ONNX export. Its model card reports F1 98.73% on a held-out HomoRich-derived test set. The local quantized model correctly marked `کتاب` and `خوب` in `کتاب خوب من` and produced plausible indices in the longer Ezafe sentence.

It is integrated as `EzafeOnnxPredictor`, loaded only when a local model directory is configured. The model's self-reported F1 is not treated as an end-to-end MOSS TTS score.

On this Linux x86 CPU, 50 warm predictions for the primary Ezafe sentence had median frontend latency 15.7 ms and p95 20.8 ms with one ONNX thread. This cost did not break the end-to-end TTFB target.

## Homographs/G2P

[`Sharif-SLPL/GE2PE`](https://github.com/Sharif-SLPL/GE2PE) is a sentence-level Persian G2P based on a reduced ByT5 architecture. The published benchmark cited by the Homo-GE2PE model card reports 47.17% homograph accuracy and approximately 0.446 seconds average inference time for base GE2PE.

[`MahtaFetrat/Homo-GE2PE-Persian`](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian) reports 3.98% PER, 76.89% homograph accuracy, and approximately 0.447 seconds average inference time on SentenceBench. It returns a Latin-like phoneme representation and is not supplied as an ONNX model.

`Ge2peHomographAdapter` supports an explicitly configured local `GE2PE.py` plus checkpoint, but phoneme output is never selected automatically. The MOSS SentencePiece tokenizer can tokenize Latin transliteration, yet the acoustic A/B probe generated severe duration expansion and poor Persian word preservation. Tokenizability is therefore not evidence that GE2PE phonemes are a supported MOSS input control.

For the current CPU/streaming objective, the built-in conservative selected-diacritic resolver is faster and transparent, while Homo-GE2PE remains an offline experimental comparator. Neither frontend option fixed the checkpoint's dominant Persian intelligibility failure.
