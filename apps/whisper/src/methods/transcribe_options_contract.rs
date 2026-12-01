use crate::device::DeviceChoice;

/// The settings of a `transcribe` call.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscribeOptions {
    /// The model name (`base`, `small.en`...).
    pub model: String,
    /// The language as a code, or `None` to find it out.
    pub language: Option<String>,
    /// Give each sentence its words.
    pub words: bool,
    /// Leave out every segment the model thinks is most likely silence.
    pub skip_silence: bool,
    /// Find the speech first (Silero) and give Whisper only the speech.
    pub vad: bool,
    /// A frame whose speech probability is above this is speech, 0 to 1.
    pub vad_threshold: f32,
    /// With `logprob_threshold`: a segment the model thinks is silence more often than this...
    pub no_speech_threshold: f32,
    /// ...and whose tokens have a mean log probability under this is left out as invented.
    pub logprob_threshold: f32,
    /// How many alternatives are weighed; 1 takes the likeliest word each time.
    pub beam_size: u64,
    /// Words to steer the model towards, such as names it gets wrong ("daygic, Ana"), given to
    /// whisper.cpp as its initial prompt; `None` for no prompt.
    pub prompt: Option<String>,
    /// The processor or a card.
    pub device: DeviceChoice,
}
