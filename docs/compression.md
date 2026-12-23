# The compact files

The exact files are 18% (plain) and 30% (coded) smaller than INT8. Little more is possible without changing a weight: the integers of
the layers have an entropy of 5.4 bits, and repeated groups practically do not occur. The compact files change the integers. The aim is
to be as close to the original floating point model as the usual INT8 export is, in much less space, and to measure this instead of
promising it. This page is about the small models. What is different for models with billions of parameters is in
[large.md](large.md#how-the-file-is-made).

One idea is used everywhere: **a number gets a step in proportion to the harm that its error does to the output of the network.** The
harm is measured, not guessed. One forward and backward pass over sample texts gives, for every input and every output of every
product, how large it is and how much the predicted distribution of the next token reacts to it (Fisher information, with labels
drawn from the model itself).

## Steps

1. **Statistics.** Second moments of all inputs, squared gradients of all outputs, joint moments for keys and values.
2. **Renumbering.** Hidden units, residual dimensions, value dimensions and tokens can be reordered without changing the
   function of the network. They are sorted so that small numbers meet in the same block, and a block of small numbers is short.
   This is free at run time.
3. **Token table.** Rows of likely tokens get finer steps. The table is a fifth of the parameters of a 135M model and is used both
   for the input and for the output.
4. **Layers, one product after the other.** A student (compressed so far) and a teacher (original) run side by side over all
   samples. Each product is first fitted by least squares to the inputs that the student will really receive, so it corrects the
   errors of the layers before it. Then it is rounded one input at a time: the error of each row is carried to the rows that are not
   rounded yet, weighted by the covariance of the inputs (the method known from GPTQ).
5. **Trellis.** The rounding of 32 neighbouring outputs is one decision. Bit 1 of every integer is the parity of bit 0 of three
   neighbours, so it is never stored, and an exhaustive search over the 16 states finds the best integers that satisfy this. At equal
   size the error is 1.06 dB lower than with plain rounding, for one parity operation at run time.
6. **Bias.** The mean error of every output goes into a bias, the mean of every input into the normalisation. Both cost nothing extra.
7. **Conversations.** Every group of 4 dimensions of keys and values gets 2 to 8 bits. Each extra bit goes where it lowers the expected
   divergence most. The average is 5.25 bits.
8. **Check.** The file is decoded again and compared integer by integer with what the compressor computed. Without a perfect match it
   is not kept.

## What did not help

Results that are worth knowing before somebody tries again.

| idea | result |
|---|---|
| Error feedback over inputs and outputs at the same time | the quadratic loss predicts the same quality, the measured divergence is worse |
| Different precision per layer (tried on layers 1 to 15) | at most 0.03 bits per weight to gain |
| Finer tokens for the table by a lower floor of the importance | worse at equal size |
| A second, finer step for some blocks | about 0.09 bits per weight, for a more complicated kernel |
| Blocks of 4 × 16 instead of 4 × 32 | about 0.06 bits per weight, for twice as many directory entries |
| A block class with one plain bit | 0.0095 bits per weight |
| All calibration rows instead of about 300 | 3% to 4% lower divergence. Used, as it costs nothing at run time |
| Correcting the finished model by training | 1.4% lower divergence after 40 steps. Not continued: it would need hours of computing |
| Scaling the scores of the finished model | the best factor is 0.99 to 1.00, so nothing is too flat or too sharp |
| Removing duplicate groups of weights | 0.04% of the groups of 8 bytes occur twice, the index would be larger than the savings |
| Turning all residual dimensions by one common rotation | 0.05 bits per weight, nearly all of it in the token table, for one more matrix in the file |
| Other axes for the values inside a head | nothing |
| A general compressor after the coded storage | LZMA makes the compact file 0.5% smaller and the exact one 2.4% |
| A linear map from the last state to the next one, as a source of guesses | right for 18% of the tokens. The table of likely tokens and copies reach 46% on the same texts |

Not tried: shaping the noise of the conversation cache. In theory it saves 0.12 to 0.18 bits per number, but the theory rests on the
assumption that failed in the first row.

## Limits

- The samples matter. They should contain the kinds of text that the model will see. `python -m zerodram samples` lets the model write
  half of the chat samples itself, which is what it will read most.
- The comparison is with the floating point file that you start from. Starting from an INT8 file, its errors are kept and new ones are
  added.
- Measured with one model family, SmolLM2. Results: [results.md](results.md).
