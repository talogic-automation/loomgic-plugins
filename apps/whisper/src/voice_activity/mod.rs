//! Where someone speaks in the sound: Silero voice activity detection, run by whisper.cpp before
//! Whisper hears the sound, so silence and noise never reach the model that writes words.

mod detect_speech_use_case;
mod speech_spans_mapper;
mod vad_model_config;

pub use detect_speech_use_case::{detect_speech, SpeechDetection};
pub use speech_spans_mapper::{keep_speech, SpeechMap};
