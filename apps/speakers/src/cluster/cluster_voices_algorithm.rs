/// The voice print of a run of one local speaker of one window.
pub struct Piece {
    /// The print, of length 1.
    pub print: Vec<f32>,
    /// The seconds of speech the print was made from.
    pub seconds: f32,
}

/// Two groups of prints join while the cosine similarity of their mean prints is at least this.
/// Prints of one voice measured 0.56 to 0.87 and of two voices at most 0.2 (synthetic voices,
/// 2026-11-10). On 14 real calls and meetings (438 minutes, 2026-11-28) the mean prints of two
/// people were at most 0.47 alike. Pyannote's Euclidean threshold (0.7045 on unnormalised means)
/// kept one voice in three groups when a voice has only a few pieces, as it has with windows 5
/// seconds apart.
pub const JOIN_SIMILARITY: f32 = 0.6;
const JOIN_DISTANCE: f32 = 1.0 - JOIN_SIMILARITY;

/// The least speech a group needs to be a voice of its own, in seconds of its pieces. Windows
/// overlap by half, so this is about 10 seconds of speech. The print of a stretch of one to three
/// seconds is too rough to reach `JOIN_SIMILARITY` with its own voice: on 14 real recordings
/// (2026-11-28) such stretches made 20 to 190 groups of under 15 seconds each, while every person
/// who spoke for real had at least 36 seconds.
pub const MIN_VOICE_SECONDS: f32 = 20.0;

struct Group {
    sum: Vec<f32>,
    seconds: f32,
}

/// One less the cosine similarity of the two summed prints.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    let length = |sum: &[f32]| sum.iter().map(|value| value * value).sum::<f32>().sqrt();
    let lengths = length(a) * length(b);
    if lengths == 0.0 {
        return 1.0;
    }
    1.0 - a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() / lengths
}

/// Puts the pieces into voices in two passes.
///
/// 1. Agglomerative clustering with centroid linkage: the two closest groups join while their mean
///    prints are at least `JOIN_SIMILARITY` alike, and, when `max_voices` is given, until there
///    are no more voices than that.
/// 2. Each piece of a group with less than `MIN_VOICE_SECONDS` of speech moves to the voice with
///    enough speech whose mean print is most like its own. When no group has enough speech (a
///    short clip), the groups stay as they are.
///
/// The local speakers of a window do not keep two pieces apart: in real recordings the speech
/// model often gives one person two local speakers, and a ban on joining them kept one person in
/// two voices with mean prints 0.97 alike.
///
/// Gives the voice of each piece; voices are numbered from 0 in the order their first piece comes.
pub fn cluster_voices(pieces: &[Piece], max_voices: Option<usize>) -> Vec<usize> {
    let mut groups: Vec<Option<Group>> = pieces
        .iter()
        .map(|piece| Some(Group { sum: piece.print.clone(), seconds: piece.seconds }))
        .collect();
    let mut owner: Vec<usize> = (0..pieces.len()).collect();
    let mut nearest: Vec<(f32, usize)> = (0..groups.len()).map(|i| closest_to(&groups, i)).collect();
    let mut alive = groups.len();
    loop {
        let best = (0..groups.len())
            .filter(|&i| groups[i].is_some())
            .min_by(|&a, &b| nearest[a].0.total_cmp(&nearest[b].0));
        let Some(i) = best else { break };
        let (distance_to, j) = nearest[i];
        let wanted = distance_to < JOIN_DISTANCE || max_voices.is_some_and(|max| alive > max);
        if !distance_to.is_finite() || !wanted {
            break;
        }
        let absorbed = groups[j].take().expect("a nearest group is alive");
        let kept = groups[i].as_mut().expect("the best group is alive");
        for (sum, value) in kept.sum.iter_mut().zip(&absorbed.sum) {
            *sum += value;
        }
        kept.seconds += absorbed.seconds;
        for piece_owner in &mut owner {
            if *piece_owner == j {
                *piece_owner = i;
            }
        }
        alive -= 1;
        nearest[i] = closest_to(&groups, i);
        for k in 0..groups.len() {
            if k == i || groups[k].is_none() {
                continue;
            }
            if nearest[k].1 == i || nearest[k].1 == j {
                nearest[k] = closest_to(&groups, k);
            } else {
                let to_kept = distance(
                    &groups[k].as_ref().expect("checked above").sum,
                    &groups[i].as_ref().expect("kept is alive").sum,
                );
                if to_kept < nearest[k].0 {
                    nearest[k] = (to_kept, i);
                }
            }
        }
    }
    fold_small_groups(pieces, &groups, &mut owner);
    let mut numbers = std::collections::HashMap::new();
    owner
        .iter()
        .map(|group| {
            let next = numbers.len();
            *numbers.entry(*group).or_insert(next)
        })
        .collect()
}

/// Moves each piece of a group under `MIN_VOICE_SECONDS` to the most alike group that has enough
/// speech. Does nothing when no group has enough speech.
fn fold_small_groups(pieces: &[Piece], groups: &[Option<Group>], owner: &mut [usize]) {
    let voices: Vec<(usize, &Group)> = groups
        .iter()
        .enumerate()
        .filter_map(|(index, group)| group.as_ref().map(|group| (index, group)))
        .filter(|(_, group)| group.seconds >= MIN_VOICE_SECONDS)
        .collect();
    if voices.is_empty() {
        return;
    }
    for (piece, piece_owner) in pieces.iter().zip(owner.iter_mut()) {
        if voices.iter().any(|(index, _)| index == piece_owner) {
            continue;
        }
        let (index, _) = voices
            .iter()
            .min_by(|a, b| distance(&piece.print, &a.1.sum).total_cmp(&distance(&piece.print, &b.1.sum)))
            .expect("checked not empty");
        *piece_owner = *index;
    }
}

/// The distance from group `i` to its closest other living group, and which group that is.
fn closest_to(groups: &[Option<Group>], i: usize) -> (f32, usize) {
    let Some(group) = groups[i].as_ref() else {
        return (f32::INFINITY, i);
    };
    groups
        .iter()
        .enumerate()
        .filter(|(k, other)| *k != i && other.is_some())
        .map(|(k, other)| (distance(&group.sum, &other.as_ref().expect("filtered").sum), k))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((f32::INFINITY, i))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(angle: f32, seconds: f32) -> Piece {
        Piece { print: vec![angle.cos(), angle.sin()], seconds }
    }

    #[test]
    fn close_prints_join_and_far_ones_stay_apart() {
        let pieces = [piece(0.0, 15.0), piece(3.0, 15.0), piece(0.1, 15.0), piece(3.1, 15.0), piece(0.05, 15.0)];
        assert_eq!(cluster_voices(&pieces, None), vec![0, 1, 0, 1, 0]);
    }

    #[test]
    fn alike_prints_join_whatever_window_they_come_from() {
        assert_eq!(cluster_voices(&[piece(0.0, 30.0), piece(0.05, 30.0)], None), vec![0, 0]);
    }

    #[test]
    fn a_ceiling_on_voices_joins_far_groups_too() {
        let pieces = [piece(0.0, 30.0), piece(1.5, 30.0), piece(3.0, 30.0)];
        assert_eq!(cluster_voices(&pieces, None), vec![0, 1, 2]);
        let joined = cluster_voices(&pieces, Some(2));
        assert_eq!(joined.iter().max(), Some(&1));
    }

    #[test]
    fn a_short_rough_piece_moves_to_the_most_alike_voice_with_enough_speech() {
        // One radian apart is 0.54 alike: too little to join, but nearer one voice than the other.
        let pieces = [piece(0.0, 25.0), piece(3.0, 25.0), piece(1.0, 2.0), piece(2.0, 1.5)];
        assert_eq!(cluster_voices(&pieces, None), vec![0, 1, 0, 1]);
    }

    #[test]
    fn a_group_with_enough_speech_stays_a_voice_however_close_to_another() {
        let pieces = [piece(0.0, 25.0), piece(1.0, 20.0)];
        assert_eq!(cluster_voices(&pieces, None), vec![0, 1]);
    }

    #[test]
    fn in_a_short_clip_with_no_voice_of_enough_speech_the_groups_stay() {
        let pieces = [piece(0.0, 3.0), piece(1.5, 3.0), piece(3.0, 3.0)];
        assert_eq!(cluster_voices(&pieces, None), vec![0, 1, 2]);
    }

    #[test]
    fn no_pieces_give_no_voices() {
        assert!(cluster_voices(&[], None).is_empty());
    }
}
