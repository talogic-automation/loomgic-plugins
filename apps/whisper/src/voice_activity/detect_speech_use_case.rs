use loomasplugins_model_cache::locate_model;
use loomasplugins_plugin_sdk::{Cancel, Failure};
use whisper_rs::{WhisperVadContext, WhisperVadContextParams, WhisperVadParams};

use super::vad_model_config::VAD_MODEL;

/// How the speech is found in a sound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechDetection {
    /// A frame whose speech probability is above this is speech, 0 to 1.
    pub threshold: f32,
    /// Processor threads the detection may use.
    pub threads: i32,
}

/// Speech shorter than this is left out as a click or a knock, in milliseconds.
const MIN_SPEECH_MS: i32 = 250;
/// A pause shorter than this does not end the speech, in milliseconds.
const MIN_SILENCE_MS: i32 = 300;
/// Sound kept before and after each span so no word is cut, in milliseconds.
const SPEECH_PAD_MS: i32 = 100;

/// The spans of `samples` (16 kHz mono) where someone speaks, as `(start, end)` in centiseconds,
/// in time order. The Silero model is downloaded once, like the Whisper models. It runs on the
/// processor: it is small, and a card is left to Whisper.
///
/// # Arguments
///
/// * `samples` - the sound, 16 kHz mono.
/// * `detection` - the threshold and the threads.
/// * `cancel` - the call, to report the download.
///
/// # Errors
///
/// A 503 that may be tried again when the model cannot be downloaded, and a 500 when whisper.cpp
/// cannot load it or run it.
pub fn detect_speech(
    samples: &[f32],
    detection: SpeechDetection,
    cancel: &Cancel,
) -> Result<Vec<(f32, f32)>, Failure> {
    let path = locate_model("whisper", &VAD_MODEL, |message| cancel.progress(message))
        .map_err(|error| Failure::status(error.code, error.message).retryable(error.retryable))?;
    let mut context_params = WhisperVadContextParams::new();
    context_params.set_use_gpu(false);
    context_params.set_n_threads(detection.threads);
    let path_text = path
        .to_str()
        .ok_or_else(|| Failure::status(500, "the voice activity model's path is not text"))?;
    let mut context = WhisperVadContext::new(path_text, context_params).map_err(|error| {
        Failure::status(
            500,
            format!("the voice activity model cannot load: {error}"),
        )
    })?;
    let mut params = WhisperVadParams::new();
    params.set_threshold(detection.threshold);
    params.set_min_speech_duration(MIN_SPEECH_MS);
    params.set_min_silence_duration(MIN_SILENCE_MS);
    params.set_speech_pad(SPEECH_PAD_MS);
    let segments = context
        .segments_from_samples(params, samples)
        .map_err(|error| {
            Failure::status(500, format!("voice activity detection failed: {error}"))
        })?;
    Ok(segments
        .map(|segment| (segment.start, segment.end))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = 16_000;

    /// A sound at `dbfs` of RMS, from a seeded noise or a tone, `seconds` long.
    fn sound(seconds: usize, dbfs: f32, tone_hz: Option<f32>) -> Vec<f32> {
        let rms = 10_f32.powf(dbfs / 20.0);
        let mut seed: u32 = 0x1234_5678;
        (0..seconds * RATE)
            .map(|index| match tone_hz {
                Some(hz) => {
                    rms * std::f32::consts::SQRT_2
                        * (std::f32::consts::TAU * hz * index as f32 / RATE as f32).sin()
                }
                None => {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    // Uniform in -1..1 has an RMS of 1/sqrt(3).
                    rms * 3_f32.sqrt() * (seed as f32 / u32::MAX as f32 * 2.0 - 1.0)
                }
            })
            .collect()
    }

    /// 16-bit mono PCM samples of a WAV file.
    fn wav(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
        bytes[data..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
            .collect()
    }

    fn spans(samples: &[f32]) -> Vec<(f32, f32)> {
        let detection = SpeechDetection {
            threshold: 0.5,
            threads: 2,
        };
        detect_speech(samples, detection, &Cancel::default()).unwrap()
    }

    /// Downloads the model once (0.9 MB), so it is run by hand:
    /// `cargo test -p loomasplugins-whisper -- --ignored`. Set `WHISPER_SPEECH_WAV` to a short
    /// synthesised spoken clip (16 kHz, 16-bit mono) to check that speech is kept.
    #[test]
    #[ignore = "downloads the voice activity model"]
    fn silence_noise_and_tones_are_not_speech_and_spoken_words_are() {
        assert!(spans(&vec![0.0; 5 * RATE]).is_empty(), "silence");
        assert!(
            spans(&sound(5, -50.0, None)).is_empty(),
            "noise at -50 dBFS"
        );
        assert!(
            spans(&sound(5, -30.0, None)).is_empty(),
            "noise at -30 dBFS"
        );
        assert!(
            spans(&sound(5, -20.0, Some(440.0))).is_empty(),
            "a 440 Hz tone"
        );
        if let Ok(path) = std::env::var("WHISPER_SPEECH_WAV") {
            let speech = wav(&path);
            // The clip at -37 dBFS of RMS, between 2 s of noise at -50 dBFS on each side.
            let rms = (speech.iter().map(|s| s * s).sum::<f32>() / speech.len() as f32).sqrt();
            let gain = 10_f32.powf(-37.0 / 20.0) / rms;
            let mut mixed = sound(2, -50.0, None);
            let at = mixed.len();
            mixed.extend(speech.iter().map(|s| s * gain));
            let end = mixed.len();
            mixed.extend(sound(2, -50.0, None));
            let found = spans(&mixed);
            assert!(!found.is_empty(), "speech at -37 dBFS");
            let cs = |sample: usize| (sample / 160) as f32;
            assert!(found
                .iter()
                .all(|&(start, stop)| start >= cs(at) - 50.0 && stop <= cs(end) + 50.0));
        }
    }
}
