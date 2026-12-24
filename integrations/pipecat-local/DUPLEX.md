# Duplex exploration: offline options vs the current cascade

Question: can we get true duplex (talk and listen at the same time, like a
phone call) instead of the current segmented cascade (record → STT → LLM →
TTS → listen again)? Two different things go by "duplex" here, so both are
checked below. Sizes/hardware were verified against the Hugging Face file
listings and upstream READMEs in Dec 2026.

## A. True duplex speech-to-speech models (Moshi and friends)

Moshi (Kyutai) is the reference full-duplex model: it models two audio
streams (user + bot) plus a text "inner monologue" stream, using the Mimi
codec at 24 kHz / 12.5 Hz frames. Theoretical latency 160 ms, practical
~200 ms **on an L4 GPU**.

Why it does not fit this project:

| Blocker | Moshi fact |
| --- | --- |
| Size | 7B-parameter temporal transformer; BF16 weights are 15,375,500,136 bytes (~15.4 GB) plus a 385 MB tokenizer. Quantized builds exist only for MLX (Mac, q4/q8) and Rust/Candle q8 — still multi-GB. |
| Hardware | Unquantized PyTorch needs a GPU with a significant amount of memory (upstream README: 24 GB). MLX path is macOS-only (tested on MacBook Pro M3). Windows is explicitly unsupported upstream. |
| Languages | English/French bilingual models. No Bahasa Melayu, no Mandarin, no Manglish code-switching, and the voice is Moshi's synthetic voice — there is no way to use Kuih voices, which are the point of this project. |
| Budget | Our whole bot budget is ~1 GB of LLM + 1 MB-class Kuih voices running on CPU. Moshi is >10x over on size alone before hardware. |

Related Kyutai models (Hibiki speech translation) share the same codebase,
size class, and English↔French scope. NVIDIA PersonaPlex is also a 7B-class
GPU speech-to-speech model. There is currently **no** true-duplex
speech-to-speech model that is small (~1 GB), CPU-friendly, and
Manglish-capable. Revisit if a ≤1 GB quantized duplex model with
Malay/Mandarin support appears.

## B. Pipecat duplex transport (continuous audio over WebSocket)

This is the other meaning of duplex: keep the existing offline cascade
(Scicom STT + small llama.cpp LLM + Kuih TTS, all self-hosted), but stream
microphone PCM continuously to a real Pipecat pipeline instead of
segment-by-segment HTTP calls. Turn-taking, VAD, and interruption are then
handled server-side by Pipecat strategies — `pipecat_app.py` already wires
Silero VADParams (confidence 0.7, start 0.2 s, stop 0.65 s),
MinWordsUserTurnStartStrategy (2+ interim words while the bot speaks), and
SpeechTimeoutUserTurnStopStrategy, but it uses the host mic/speaker via
LocalAudioTransport.

What a browser spike needs (Pipecat 1.19.0, checked in the installed
package):

- Server: `pipecat.transports.websocket.server.WebSocketServerTransport`
  with `pipecat.serializers.protobuf.ProtobufFrameSerializer` (or the
  RTVI client serializer/transport in
  `pipecat.transports.websocket.rtvi_client`), wrapping the same services
  as `pipecat_app.py` in a PipelineTask.
- Browser client: small WebSocket + protobuf encode/decode for
  InputAudioRawFrame / OutputAudioRawFrame, a jitter buffer feeding a
  WebAudio playback clock, and echo cancellation from getUserMedia
  (the browser already captures audio for the tester today).
- Keeping the segmented tester as fallback: `/ui` stays the simple
  example; the duplex spike would be a separate route/app so nothing
  working is at risk.

Expected gains: audio starts as soon as the LLM/TTS produce it (no
segment round-trips), interruption is pipeline-native, and turn-taking
strategies (including LLM turn-completion markers) become available.
Costs/risks: protobuf framing must match the server serializer exactly,
audio clocking/playout needs care to avoid drift, and debugging is harder
than the HTTP tester (logs become frame traces). Estimate: a focused
spike of a few days, not hours.

## Recommendation

1. **Stay on the segmented cascade for now.** With VAD interruption,
   streamed LLM tokens, sentence-pipelined TTS, and model preloading on
   Start, it already behaves duplex-like for conversation, at ~1–2 s to
   first audio on CPU, fully offline and self-hosted.
2. **Skip Moshi-class models** until a small, CPU-capable, Malay/Mandarin
   duplex model exists — they fail size, hardware, OS, and language
   requirements simultaneously for Kuih.
3. **If a more duplex feel is wanted**, do the Pipecat WebSocket spike
   (option B) as a separate route reusing `pipecat_app.py` services,
   keeping the current tester untouched as the simple fallback.
