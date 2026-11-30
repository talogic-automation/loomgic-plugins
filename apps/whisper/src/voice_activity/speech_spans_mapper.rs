/// Samples in one centisecond at 16 kHz.
const SAMPLES_PER_CS: usize = 160;
/// The silence put between two kept spans, so Whisper hears where one ends: 0.1 s, as whisper.cpp
/// does when it runs the detection itself.
const GAP_SAMPLES: usize = 1_600;

/// One kept span: where it starts in the sound Whisper hears and in the source, and its length,
/// all in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    heard_start: usize,
    source_start: usize,
    len: usize,
}

/// Turns a time in the sound Whisper heard (only the speech) back into the time of the source.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpeechMap {
    pieces: Vec<Piece>,
}

impl SpeechMap {
    /// The source time of `heard_cs`, a time in centiseconds in the sound Whisper heard. A time in
    /// the silence put between two spans is the end of the span before it.
    ///
    /// # Arguments
    ///
    /// * `heard_cs` - centiseconds from the start of the sound Whisper heard.
    ///
    /// # Returns
    ///
    /// Centiseconds from the start of the source sound; `heard_cs` when nothing was kept.
    pub fn source_cs(&self, heard_cs: i64) -> i64 {
        let heard = usize::try_from(heard_cs.max(0)).unwrap_or(0) * SAMPLES_PER_CS;
        let Some(piece) = self
            .pieces
            .iter()
            .rev()
            .find(|piece| piece.heard_start <= heard)
            .or_else(|| self.pieces.first())
        else {
            return heard_cs;
        };
        let source = piece.source_start + heard.saturating_sub(piece.heard_start).min(piece.len);
        i64::try_from(source / SAMPLES_PER_CS).unwrap_or(i64::MAX)
    }
}

/// The speech of `samples` only: the spans in `spans_cs` (start and end in centiseconds, as the
/// detection gives them) put one after the other, with 0.1 s of silence between two, and the map
/// back to the source times. Overlapping spans are joined; spans are kept inside the sound.
///
/// # Arguments
///
/// * `samples` - the source sound, 16 kHz mono.
/// * `spans_cs` - the speech spans, `(start, end)` in centiseconds, in time order.
///
/// # Returns
///
/// The sound to give Whisper, empty when no span holds a sample, and its `SpeechMap`.
pub fn keep_speech(samples: &[f32], spans_cs: &[(f32, f32)]) -> (Vec<f32>, SpeechMap) {
    let to_sample = |cs: f32| {
        // The detection gives non-negative centiseconds; anything else is the start.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a centisecond count of a sound fits a usize once it is clamped at zero"
        )]
        let at = (cs.max(0.0) as usize) * SAMPLES_PER_CS;
        at.min(samples.len())
    };
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for &(start_cs, end_cs) in spans_cs {
        let (start, end) = (to_sample(start_cs), to_sample(end_cs));
        if end <= start {
            continue;
        }
        match joined.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => joined.push((start, end)),
        }
    }
    let mut heard = Vec::new();
    let mut pieces = Vec::new();
    for (index, (start, end)) in joined.into_iter().enumerate() {
        if index > 0 {
            heard.resize(heard.len() + GAP_SAMPLES, 0.0);
        }
        pieces.push(Piece {
            heard_start: heard.len(),
            source_start: start,
            len: end - start,
        });
        heard.extend_from_slice(&samples[start..end]);
    }
    (heard, SpeechMap { pieces })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_speech_is_kept_with_a_short_silence_between_two_spans() {
        let samples: Vec<f32> = (0..160_000).map(|index| index as f32).collect();
        // 1 s to 2 s and 5 s to 5.5 s of a 10 s sound.
        let (heard, _) = keep_speech(&samples, &[(100.0, 200.0), (500.0, 550.0)]);
        assert_eq!(heard.len(), 16_000 + GAP_SAMPLES + 8_000);
        assert_eq!(heard[0], 16_000.0);
        assert_eq!(heard[16_000], 0.0, "the gap is silence");
        assert_eq!(heard[16_000 + GAP_SAMPLES], 80_000.0);
    }

    #[test]
    fn times_whisper_gives_go_back_to_the_source() {
        let samples = vec![0.0; 160_000];
        let (_, map) = keep_speech(&samples, &[(100.0, 200.0), (500.0, 550.0)]);
        assert_eq!(map.source_cs(0), 100);
        assert_eq!(map.source_cs(50), 150);
        // In the gap after the first span: its end.
        assert_eq!(map.source_cs(105), 200);
        // The second span starts at 1 s + 0.1 s in what Whisper heard.
        assert_eq!(map.source_cs(110), 500);
        assert_eq!(map.source_cs(130), 520);
        // Past the end: the end of the last span.
        assert_eq!(map.source_cs(900), 550);
    }

    #[test]
    fn overlapping_spans_join_and_spans_stay_inside_the_sound() {
        let samples = vec![0.5; 16_000];
        let (heard, map) = keep_speech(
            &samples,
            &[(10.0, 50.0), (40.0, 80.0), (90.0, 400.0), (300.0, 300.0)],
        );
        assert_eq!(
            heard.len(),
            70 * SAMPLES_PER_CS + GAP_SAMPLES + 10 * SAMPLES_PER_CS
        );
        assert_eq!(map.source_cs(0), 10);
        assert_eq!(map.source_cs(80), 90);
    }

    #[test]
    fn no_span_keeps_nothing() {
        let (heard, map) = keep_speech(&[0.1; 1_000], &[]);
        assert!(heard.is_empty());
        assert_eq!(map.source_cs(42), 42);
    }
}
