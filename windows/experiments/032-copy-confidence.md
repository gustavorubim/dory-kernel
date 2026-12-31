# 032. Require a stronger match before copying

**Branch** `win/032-copy-confidence`

## Before coding

**Idea F15.** On short recurring phrases, the last occurrence may lead into a different continuation. Use 031's real0 traces to test a single minimum suffix length for copying in place of the current fallback from three to two tokens. Also check whether the existing continuation probability is too high for short matches. Keep all current neural probabilities, pass prices and the exact token chooser.

**Prediction.** Current replay makes 627 copy choices out of 5819 passes. If 300 of those pay for an eight-token verification instead of four and gain little, 300 × (13.28 − 9.53) ms / 61.67 s = 1.82% potential. Losing 35 useful copies at 10 ms each costs 0.57%. Decode ×1.013, memory ×1.000, prefill ×1.000, **score +1.3%**. A single well-chosen minimum would also remove the loop over match lengths.

**Sources.** [031](031-pass-prices.md) traces on local real0 training data, and the existing copy selection in draft().
