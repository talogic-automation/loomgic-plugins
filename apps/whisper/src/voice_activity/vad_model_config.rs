use loomasplugins_model_cache::ModelFile;

/// The Silero voice activity model (MIT) as a ggml file for whisper.cpp, from `ggml-org/whisper-vad`
/// on Hugging Face, pinned to one commit so the checksum holds. It is 0.9 MB.
pub const VAD_MODEL: ModelFile = ModelFile {
    file: "ggml-silero-v6.2.0.bin",
    url: "https://huggingface.co/ggml-org/whisper-vad/resolve/9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v6.2.0.bin",
    sha256: "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987",
    bytes: 885_098,
};
