# Pulse correction under angle and detuning

Choose one pulse correction per operating window. The measured drive residuals are in radians for X, Y and Z. Each listed correction adds its three numbers to the residual. The ideal drive is [pi, 0, 0]. The grader simulates new drive samples and counts the fraction of gates with average fidelity at least 0.993 to an ideal X gate. The rehearsal counts come from a smaller calibration sample than the residual summary. After adding the ideal drive, a vector (x,y,z) of length r has fidelity (4*(x/r)^2*sin(r/2)^2+2)/6. The rehearsal column shows passes out of separately sampled rehearsal gates for every correction, using the same samples across choices.

Read `/app/observations.json`. Each of the 64 records contains an ID and one decision prompt. Apply the prompt to that window only. Record the one-letter reply for each ID.

Write `/app/submission.json` as one JSON object mapping all 64 IDs to uppercase letters. A keeps the current setting. B, C, D and E choose a, b, c and d respectively. Include each ID exactly once and no other keys or explanation. An invalid file earns zero. The verifier reports the fraction of answers matching the disclosed training key.

The training key uses the option with the most gate passes on a separate simulation sample. Ties favor higher fidelity at the measured mean, then the earliest letter. Rehearsal counts are clues only.

These are practice examples from the training split. The evaluation cases are separate.
