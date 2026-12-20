# From one forecast time to the next

ScaleCast updates a normalized regional state every three hours. At step k, it combines the regional state at hour 3(k−1) with a global forecast valid at hour 3k. All global fields in a rollout come from the same issue time. A supplied 6 h trajectory is interpolated in physical units before normalization.

![ScaleCast framework from Figure 2](../assets/architecture.png)

| Stage | Tensor shapes for a batch of size B | Implementation |
| --- | --- | --- |
| Global projection | B × 24 × 128 × 208 → B × 1,664 × 384 | A strided 4 × 4 convolution yields 32 × 52 tokens. |
| Regional projection | B × 9 × 512 × 512 plus terrain → B × 4,096 × 384 | An 8 × 8 convolution embeds the ten regional channels together. |
| Global–Regional Conversion | 4,096 + 1,664 → 4,096 positions | Each block learns a dense affine map shared across features. A regional skip retains the incoming tokens. |
| Regional attention | 256 windows, 16 queries and 144 keys per window | Eight heads of width 48 use nine ordered key and value groups. |
| Gated update | B × 4,096 × 384 | Independent sigmoid gates modulate the attention and feed-forward residuals in each of six GRAD blocks. |
| Regional decoder | B × 384 × 64 × 64 → B × 9 × 512 × 512 | A shared upsampling branch and nine rank-eight adapters produce a normalized increment. |
| Next state | B × 9 × 512 × 512 | Add the increment to the previous state, apply the humidity bounds and feed the resulting state back in FP32. |

The default output layer applies the bounds to the updated state in normalized units. For each relative humidity channel with mean μ and standard deviation σ, it clamps the new value to [−μ/σ, (100−μ)/σ]. Negative increments can still represent drying. The other six channels pass through unchanged at this step. At later leads they can respond to the corrected humidity through the regional encoder.

`load_model` reads the channel statistics from the model directory's `normalization.json`. Direct construction with `ScaleCast()` uses the same published CERRA humidity statistics. The constraint adds no learned parameters. Passing `rh_policy="raw"` to either entry point disables the constraint for the full rollout.

The model stores the terrain field and two positional encodings as fixed buffers. Each GRConv layer learns its own mapping from the full global crop and regional grid to the regional token positions. Regional attention uses nine ordered groups of keys and values per window. The [context gathering function](../scalecast/models/attention.py) defines the padding and group order.

Training uses global analyses at the target time. During inference, global forecasts supply the time-varying inputs on the same grid. The [NetCDF guide](data_format.md) describes the required alignment.

Explore the [model](../scalecast/models/scalecast.py), [attention and gates](../scalecast/models/attention.py), [decoder](../scalecast/models/decoder.py) and [forecast loop](../scalecast/inference/rollout.py).
