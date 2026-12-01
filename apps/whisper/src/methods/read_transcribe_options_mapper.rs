use loomasplugins_plugin_sdk::{flag, number, text, whole_number, Failure};
use serde_json::Value;

use crate::device::DeviceChoice;
use crate::models::{model_named, model_names};

use super::transcribe_options_contract::TranscribeOptions;

/// The model used when the call names none.
pub const DEFAULT_MODEL: &str = "base";

/// The longest prompt, in characters: whisper.cpp keeps at most half its 448-token context for
/// the prompt, so a longer one is cut by the model anyway.
pub const MAX_PROMPT_CHARS: usize = 600;

/// A setting already checked to be in a small range, as whisper.cpp takes it.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the settings are checked to be small numbers first"
)]
fn small(value: f64) -> f32 {
    value as f32
}

/// Reads the settings of a `transcribe` call, each with its default when it is not given. A model,
/// a language or a device that is not one is a 400 that says what was wrong.
pub fn read_transcribe_options(params: &Value) -> Result<TranscribeOptions, Failure> {
    let model = text(params, "model", Some(DEFAULT_MODEL), 40)?.unwrap_or_default();
    if model_named(&model).is_none() {
        return Err(Failure::status(
            400,
            format!(
                "there is no model {model:?}: choose one of {}",
                model_names().join(", ")
            ),
        ));
    }
    let language = text(params, "language", None, 10)?
        .filter(|code| !code.trim().is_empty() && code != "auto");
    if let Some(code) = &language {
        if whisper_rs::get_lang_id(code).is_none() {
            return Err(Failure::status(
                400,
                format!("{code:?} is not a language code Whisper knows (en, pt, de...)"),
            ));
        }
    }
    let device_text = text(params, "device", Some("auto"), 10)?.unwrap_or_default();
    let device = DeviceChoice::parse(&device_text).ok_or_else(|| {
        Failure::status(
            400,
            format!("device must be auto, cpu, gpu or gpu:N, not {device_text:?}"),
        )
    })?;
    Ok(TranscribeOptions {
        model,
        language,
        words: flag(params, "words", false)?,
        skip_silence: flag(params, "skipSilence", false)?,
        vad: flag(params, "vad", true)?,
        vad_threshold: small(number(params, "vadThreshold", 0.5, 0.05, 0.95)?),
        no_speech_threshold: small(number(params, "noSpeechThreshold", 0.6, 0.0, 1.0)?),
        logprob_threshold: small(number(params, "logprobThreshold", -1.0, -10.0, 0.0)?),
        beam_size: whole_number(params, "beamSize", 5, 1, 10)?,
        prompt: text(params, "prompt", None, MAX_PROMPT_CHARS)?
            .map(|prompt| prompt.trim().to_string())
            .filter(|prompt| !prompt.is_empty()),
        device,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn defaults_and_wrong_settings() {
        let options = read_transcribe_options(&json!({})).unwrap();
        assert_eq!(
            (options.model.as_str(), options.language, options.beam_size),
            (DEFAULT_MODEL, None, 5)
        );
        assert_eq!(
            (
                options.vad,
                options.vad_threshold,
                options.no_speech_threshold,
                options.logprob_threshold
            ),
            (true, 0.5, 0.6, -1.0)
        );
        assert!(
            !read_transcribe_options(&json!({ "vad": false }))
                .unwrap()
                .vad
        );
        assert_eq!(
            read_transcribe_options(&json!({ "language": "pt" }))
                .unwrap()
                .language
                .as_deref(),
            Some("pt")
        );
        for (params, wanted) in [
            (json!({ "model": "huge" }), "no model"),
            (json!({ "language": "xx" }), "language code"),
            (json!({ "device": "vulkan" }), "device must be"),
            (json!({ "beamSize": 0 }), "beamSize"),
            (json!({ "vadThreshold": 1.5 }), "vadThreshold"),
            (json!({ "noSpeechThreshold": -0.1 }), "noSpeechThreshold"),
            (json!({ "logprobThreshold": 1 }), "logprobThreshold"),
        ] {
            let failure = read_transcribe_options(&params).unwrap_err();
            assert!(failure.message.contains(wanted), "{}", failure.message);
        }
    }

    #[test]
    fn a_prompt_is_trimmed_and_an_empty_or_too_long_one_is_none_or_refused() {
        assert_eq!(read_transcribe_options(&json!({})).unwrap().prompt, None);
        assert_eq!(
            read_transcribe_options(&json!({ "prompt": "  daygic, loomgic  " }))
                .unwrap()
                .prompt
                .as_deref(),
            Some("daygic, loomgic")
        );
        assert_eq!(
            read_transcribe_options(&json!({ "prompt": "   " }))
                .unwrap()
                .prompt,
            None
        );
        let long = "x".repeat(MAX_PROMPT_CHARS + 1);
        assert!(read_transcribe_options(&json!({ "prompt": long }))
            .unwrap_err()
            .message
            .contains("prompt"));
        assert!(read_transcribe_options(&json!({ "prompt": 5 })).is_err());
    }
}
