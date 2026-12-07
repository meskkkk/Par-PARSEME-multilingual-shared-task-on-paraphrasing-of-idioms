# Prompt suggestions from the Run 3 error analysis

1. Idiom partly removed: 759 sentences (47.4%). They pass the check but keep half the idiom (e.g. SL 'začaran krog' -> 'krog'). Suggestion: say that ALL marked words must go and be replaced by words that carry the whole meaning, not just one word deleted.

2. Idiom left in (identical to input + idiom not removed): 158 sentences (9.9%), all scoring 0. Rate of score 0 by type: nominal 8.9%, verbal 11.7%; worst language KA (28.7%). Suggestion: say that every [[ ]] expression must be replaced even if it looks like a normal term or name (e.g. 'Ministry of Health' -> 'the ministry in charge of health'), and that copying it unchanged is wrong.

3. Words changed outside the idiom or wrong length: 60 sentences (3.7%) (54 changed outside, 6 too short/long). Suggestion: repeat at the end of the prompt 'every word outside [[ ]] must appear exactly as in the input', since a reminder close to the answer is followed better.
