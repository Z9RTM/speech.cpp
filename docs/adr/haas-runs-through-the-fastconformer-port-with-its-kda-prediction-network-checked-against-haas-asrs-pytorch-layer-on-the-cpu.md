# Haas runs through the FastConformer port with its KDA prediction network, checked against Haas-ASR's PyTorch layer on the CPU

## Context

Third Intelligence's Haas models are Japanese recognizers built as NVIDIA's parakeet-tdt is: a FastConformer encoder,
greedy TDT and a NeMo checkpoint. Their prediction network is not NeMo's LSTM but Haas-ASR's `KDATransducerDecoder`:
two blocks of Kimi Delta Attention and a final layer norm. Their SentencePiece vocabulary has byte fallback, so a
character outside it is written as the byte pieces of its UTF-8.

Haas-ASR, the inference package of the model cards, runs each Kimi Delta Attention layer either as
flash-linear-attention's `KimiDeltaAttention`, whose Triton kernels need a CUDA GPU, or as its own `TorchKDALayer`, a
PyTorch layer with fla's parameters that computes the same recurrence step by step in float32, which it chooses on any
other device. Haas-ASR pins NeMo below 2.8, where speech.cpp's other FastConformer checkpoints are dumped with NeMo
3.0.0.

Haas-ja-v1.0's dumps taken both ways agree as float32 rounding explains: fla's kernels on a CUDA GPU with the rest on
an x86 CPU, and `TorchKDALayer` with the rest on an Apple M5's CPU, gave the same text for all eleven FLEURS utterances
and prediction outputs within 106 to 120 dB of each other, as close as the two machines' features (104 to 126 dB) and
encoder outputs (104 to 117 dB) (2026-12-18).

## Decision

- **A model of the family `fastconformer`**, whose file names its prediction network, LSTM or KDA, and the piece of
  each byte. A KDA layer's step is ggml's own operations, its recurrence `ggml_gated_delta_net()` with a gate per key
  channel, as both of Haas-ASR's layers compute it in float32.
- **The reference is Haas-ASR at its pinned commit with NeMo 2.7.3, in an environment of its own, loaded by its
  `load_model()` on the CPU in float32 with the KDA backend `torch`**, so that every stage, the prediction network's
  included, is computed and recorded on the CPU as for every other FastConformer checkpoint, on the machines the other
  references run on.
- **Byte pieces decode as SentencePiece decodes them**, and the text is NeMo's. NeMo's timestamps decode each byte
  piece alone, so a character of byte pieces stands in NeMo's words and segments as one U+FFFD per byte; speech.cpp's
  segments hold the character, so that the segments joined are the text.

The alternatives were turned down:

- A family of its own. Its frontend, encoder, joint, TDT decoding, times and detokenizer are the FastConformer port's;
  only the prediction network's step differs, behind the step the decodings already take.
- fla's kernels on a CUDA GPU as the reference. Its dumps need a rented Linux machine with an NVIDIA GPU for every
  model and every change of a stage, and its prediction outputs differ from `TorchKDALayer`'s by rounding alone.
- The whole reference on a GPU. NeMo's joint returns its log-softmax on the CPU alone, CUDA graphs would run the
  label-looping decoding where nothing records its steps, and the encoder's dumps would no longer come from the CPU's
  float32 as the other checkpoints' do.
- bfloat16 dumps, the model cards' precision. The checks compare float32 stages, and the F32 file holds the
  checkpoint's bfloat16 weights exactly.

## Consequences

The reference of Haas runs wherever Haas-ASR's environment installs, the Mac the other references run on included.
