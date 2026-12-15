# Readout classification under offset and covariance

Choose one readout rule per operating window. Each rule gives an I weight, a Q weight and a threshold. It predicts 1 where weight_I*I+weight_Q*Q is at least the threshold, and 0 otherwise. The calibration means are listed in preparation order 0 then 1. The common covariance is estimated from labeled calibration samples. Rehearsal counts come from a smaller labeled sample than the reported means and covariance. They list the number of correct predictions for each label.

I and Q are the two measured quadratures. Within each window, the simulator draws them from a bivariate Gaussian for each prepared state. The two states share a covariance matrix. Choose the rule that maximizes balanced accuracy, giving the correct classification rate for each state equal weight.

Read `/app/observations.json`. Each of the 64 records contains an ID and one decision prompt. Apply the prompt to that window only. Record the one-letter reply for each ID.

Write `/app/submission.json` as one JSON object mapping all 64 IDs to uppercase letters. A keeps the current setting. B, C, D and E choose a, b, c and d respectively. Include each ID exactly once and no other keys or explanation. An invalid file earns zero. The verifier reports the fraction of answers matching the disclosed training key.

The training key uses the option with the most correct classifications across equally sized samples of both states on a separate simulation sample. Ties favor higher estimated balanced accuracy under the fitted Gaussian model, then the earliest letter. Rehearsal counts are clues only.

These are practice examples from the training split. The evaluation cases are separate.
