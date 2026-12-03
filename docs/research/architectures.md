# Encoder and policy architectures for an ETF-agnostic SAC portfolio agent (daily, small data)

## TL;DR

1. **Better inputs come before a better encoder.** At daily frequency with a few thousand days and around 100 highly correlated ETFs, the strongest evidence favours shallow networks on well-normalised, multi-horizon inputs. Your current 9 raw trailing returns are thin, and they aren't scaled by volatility. That probably limits you more than having no temporal encoder does.
2. **Your current design is already the right skeleton.** A shared per-ETF network plus pooling across ETFs is the EIIE / DeepSets pattern. Refactor it into three swappable parts: an **encoder** (per ETF, over a time window), a **mixer** (across ETFs, permutation-equivariant), and a **head** (per ETF). Then upgrade the parts one at a time.
3. **Use a fixed lookback window with a feed-forward, convolutional or attention encoder. Don't use recurrent policies.** R2D2-style replay of hidden states is a lot of complexity for little expected gain at daily frequency.
4. **Cross-asset self-attention is the most promising architectural upgrade.** Deep temporal encoders (LSTM, Transformer, Mamba) have the weakest evidence for your data size.
5. **TorchRL pitfall (checked in the installed source):** if the actor and critic share an encoder module, `SACLoss` gives the critic a *detached* copy of the shared parameters. So the actor trains the encoder and the critic doesn't, which is the opposite of the SAC-AE / DrQ convention.

---

## 1. Survey: architectures and what the evidence says

### 1.1 Temporal encoders (per asset, over a lookback window)

**1D CNN / EIIE.** Jiang, Xu & Liang 2017, *A Deep RL Framework for the Financial Portfolio Management Problem* (https://arxiv.org/abs/1706.10059). This paper introduced "Ensemble of Identical Independent Evaluators": one small network shared across assets, which is exactly your PerETF idea. It also introduced a cash bias, feeding the previous weights back in (PVM), and a CNN over a 50-step window. The CNN beat their RNN and LSTM variants. **Caveat:** the setting was 30-minute crypto bars, 11 assets, and a 2016–17 bull market, so it doesn't transfer directly to daily ETFs. The design patterns are the lasting contribution, not the CNN result.

**LSTM / GRU.**
- Lim, Zohren & Roberts 2019, *Enhancing Time-Series Momentum Strategies Using Deep Neural Networks* ("Deep Momentum Networks", https://arxiv.org/abs/1904.04912). Daily data, about 88 futures. LSTMs that output positions directly beat classical trend following. **Its inputs were hand-built:** returns over 1, 21, 63, 126 and 252 days divided by volatility, plus MACD signals. The LSTM sat on top of strong features, not raw prices.
- Zhang, Zohren & Roberts 2020, *Deep Learning for Portfolio Optimisation* (https://arxiv.org/abs/2005.13665). An LSTM trained end to end on Sharpe ratio over **4 ETFs** (VTI, AGG, DBC, VIX), daily. This is the setting closest to yours, but with fixed assets and no ETF-agnosticism.
- Fischer & Krauss 2018, *Deep learning with LSTM networks for financial market predictions* (EJOR, https://doi.org/10.1016/j.ejor.2017.11.054). S&P 500, daily, 240-day window. The LSTM beat random forests and logistic regression, but **the edge mostly disappeared after about 2010**. That's an honest data point on whether such signals last.

**Transformers.**
- Temporal Fusion Transformer (Lim et al. 2021, https://arxiv.org/abs/1912.09363): built for multi-horizon forecasting with known future inputs, which is mostly irrelevant here.
- Momentum Transformer (Wood, Giegerich, Roberts & Zohren 2021, https://arxiv.org/abs/2112.08534): an LSTM plus attention version of DMN on daily futures. It improved on the LSTM mainly around regime changes, with extra changepoint-detection features. The gains are modest and depend on the features.
- DLinear (Zeng et al. 2023, *Are Transformers Effective for Time Series Forecasting?*, https://arxiv.org/abs/2205.13504): a single linear layer beat the Transformers of the time on long-horizon forecasting benchmarks. Those benchmarks are not financial returns, but the lesson carries over strongly to low-signal data.
- PatchTST (Nie et al. 2023, https://arxiv.org/abs/2211.14730): splits the series into patches and treats each channel independently. Its "channel independence" is a shared per-series model, the same idea as yours.
- **iTransformer** (Liu et al. 2024, https://arxiv.org/abs/2310.06625): embeds each variable's *whole lookback window with an MLP* and then attends across variables. Read "variable" as "ETF" and that's exactly **flat-window MLP encoder plus cross-asset self-attention**: permutation-equivariant and fine with a variable count. It's the cleanest published template for your factorised design.

**State space models (Mamba, Gu & Dao 2023, https://arxiv.org/abs/2312.00752).** Mamba's advantages show up on very long sequences. With windows of 20–250 days there's no reason to choose it over a CNN or a small attention model. I'd skip it.

**Time-series foundation models.** Rahimikia et al. 2025, *Re(Visiting) Time Series Foundation Models in Finance* (https://arxiv.org/abs/2511.18578), found Chronos and TimesFM used zero-shot weak on daily excess returns, behind CatBoost and LightGBM, with poor long-short portfolios. Noguer i Alonso & Franklin 2026 (https://arxiv.org/abs/2606.27100) call them "useful priors, not reliable sources of alpha". Not worth trying for you.

### 1.2 Interaction across assets (must stay permutation-equivariant and work with any ETF count)

- **DeepSets** (Zaheer et al. 2017, https://arxiv.org/abs/1703.06114) proves that any permutation-invariant function can be written as `rho(sum phi(x_i))`. Your mean-pooled context is the equivariant version of this. It's a sound baseline, but every ETF sees the same summary.
- **Set Transformer** (Lee et al. 2019, https://arxiv.org/abs/1810.00825) adds self-attention blocks with no positional encoding, which are permutation-equivariant, and attention-based pooling. In PyTorch, `nn.TransformerEncoderLayer` with no positional encoding plus a `src_key_padding_mask` gives exactly this, including padding for a variable N. Cost grows with N², which is trivial at N of 10–30.
- **AlphaStock** (Wang et al., KDD 2019, https://arxiv.org/abs/1908.02646): a per-stock LSTM with attention over history, then "Cross-Asset Attention" to produce winner scores, then long/short, trained with RL on a Sharpe objective. This is the factorised design in an RL setting.
- **Portfolio Transformer** (Kisiel & Gorse 2022, https://arxiv.org/abs/2206.03246): end to end on Sharpe and builds on Zhang et al. Its asset count is fixed.
- **Cross-sectional ranking with self-attention** (Poh, Lim, Zohren & Roberts 2021, https://arxiv.org/abs/2105.10019): a Transformer re-ranks 31 currencies and lifts Sharpe by about 30% over the base ranker. This is direct evidence that **attention across assets adds value even when temporal modelling is simple**.
- **Deep Learning Statistical Arbitrage** (Guijarro-Ordonez, Pelger & Zanotti 2021, https://arxiv.org/abs/2106.04028): a CNN plus Transformer over a time window per asset, applied to factor residuals of daily US large-cap stocks, with strong out-of-sample Sharpe. The temporal model works here because the inputs are *mean-reverting residuals*, a cleaner signal than raw returns.
- **Graph neural networks over correlation or sector graphs** (e.g. Feng et al. 2019, *Temporal Relational Ranking*, https://arxiv.org/abs/1809.09441). Self-attention learns a dense, data-dependent graph, so a hand-made correlation graph adds hyperparameters and estimation noise for little gain. For ETFs, which have no clean relation graph, attention covers this.

### 1.3 Honest evidence: when do deep models beat simple ones?

- **Gu, Kelly & Xiu 2020, *Empirical Asset Pricing via Machine Learning*** (RFS, https://doi.org/10.1093/rfs/hhaa009). Monthly US stocks, about 30k stocks over 60 years, 900+ features. Neural nets did best, peaking at **3 hidden layers (NN3); deeper was worse**. Monthly out-of-sample R² was about 0.4%. Your dataset is orders of magnitude smaller in effective size: ETFs are highly correlated, so the effective breadth is maybe 10–20 independent bets, not 100. That pushes the best capacity even lower.
- **The "virtue of complexity" debate.** Kelly, Malamud & Zhou 2024 (JF, https://doi.org/10.1111/jofi.13298) argue that heavily over-parameterised ridge models on random features improve market-timing Sharpe. Nagel 2025, *Seemingly Virtuous Complexity in Return Prediction* (NBER w34104, https://www.nber.org/papers/w34104), shows that this setup collapses into **volatility-timed momentum**, and that it builds the same strategy even on simulated data with reversals. In short, the "complexity" was a hidden simple prior. Treat claims that bigger models help as unproven for your setting.
- **1/N is hard to beat.** DeMiguel, Garlappi & Uppal 2009, *Optimal Versus Naive Diversification* (RFS, https://doi.org/10.1093/rfs/hhm075). With estimation error, equal weighting beats most optimised portfolios unless you have very long samples. Your last commit (evaluation starting from an even cash split) fits that view. **Equal weight should be the baseline every experiment has to beat.**
- **Backtest overfitting.** Bailey & López de Prado 2014, *The Deflated Sharpe Ratio* (https://doi.org/10.3905/jpm.2014.40.5.094). Every architecture and seed you try raises the bar for a genuine result.
- **Deep RL against classical methods.** Sood et al., *Deep RL for Optimal Portfolio Allocation: A Comparative Study with Mean-Variance Optimization* (FinPlan@ICAPS 2023; arXiv 2026, https://arxiv.org/abs/2602.17098). One of the few head-to-head comparisons of RL against mean-variance optimisation. It's worth reading for practical setup lessons. I didn't verify its numbers.

**Verdict.** The strong evidence covers: (a) features scaled by volatility over multiple horizons, (b) shallow nets with parameters shared across assets, and (c) attention across assets, which has modest but repeated support. Evidence is weak or mixed for deep temporal encoders on raw daily returns, and hype-level for foundation models and Mamba at this scale.

---

## 2. How to combine models

### 2a. Factorised design: encoder, then mixer, then head

```
obs window x: [..., N, W, F]   (N ETFs, W days, F per-day features)
  encoder (shared per ETF):  x -> h: [..., N, D]
  + concat per-ETF scalars (current weight) -> [..., N, D+1]
  mixer (equivariant):       h -> h': [..., N, D]    (Identity | MeanPoolConcat | SelfAttention)
  actor head (per ETF):      h' -> (loc, scale): [..., N, 2]
  critic: concat action_i -> per-ETF MLP -> mean-pool (+ cash) -> Q
```

- **Treat cash as a learned token** inside the mixer rather than concatenating a scalar. It joins attention like any ETF and is dropped before the per-ETF head. That keeps the logic in one place.
- The time window covers only *slow-changing market features*. Add the current portfolio weight after the encoder, because it's part of the agent's state, not a time series.

### 2b. Two-stage forecasting compared with end-to-end training

- **Two-stage:** fit a supervised forecaster, then feed its predictions to RL as features. Examples: ridge or LightGBM predicting 5- or 21-day forward returns scaled by volatility, plus realised volatility, on the *training ETFs and period only*. It's cheap, easy to diagnose (check information coefficient and R² before touching RL), and the forecaster gets a far stronger learning signal than SAC's noisy reward. Volatility is very predictable and returns barely are. A good volatility forecast alone helps sizing a lot.
- **End-to-end** (Zhang 2020, DMN, Portfolio Transformer) optimises the real objective but learns from much weaker gradients. With a few thousand days, two-stage features are usually the better first bet.
- **Auxiliary losses on the shared encoder** sit in between. Examples: UNREAL (Jaderberg et al. 2016, https://arxiv.org/abs/1611.05397) and SPR (Schwarzer et al. 2021, https://arxiv.org/abs/2007.05929). A head predicting next-k-day volatility-scaled return and realised volatility from `h` gives the encoder dense supervision. It costs little, under 10% extra compute, and protects against the critic's TD target being the encoder's only training signal.

### 2c. Ensembles, mixtures of experts and regimes

- **Critic ensembles.** REDQ (Chen et al. 2021, https://arxiv.org/abs/2101.05982) and DroQ (Hiraoka et al. 2021, https://arxiv.org/abs/2110.02034) reduce overestimation and allow more updates per sample. `SACLoss(num_qvalue_nets=K)` already vmaps K critics. Trying K=5–10 is mostly a config change, at roughly K/2 times the critic cost.
- **Ensembles across seeds at evaluation** (average the portfolio weights of 5 seed policies). This is the cheapest reliable variance reduction you can get, and you need the multiple seeds for honest evaluation anyway. Do it early.
- **Mixture of experts or regime switching.** Too little data to train gating reliably. A regime feature such as trailing market volatility or drawdown, fed to the mixer, gets most of the benefit. Skip mixture of experts.

### 2d. Pretraining or self-supervised encoders

- The idea: pretrain the per-ETF encoder across all universe ETFs in the *training period* (masked reconstruction as in PatchTST, or a forward return and volatility target), then freeze it or fine-tune it under SAC. This is legitimate because the encoder never sees evaluation ETFs or dates. It's essentially two-stage training with a learned representation.
- Expect gains only if the supervised step (2b) already shows real out-of-sample information coefficient. Otherwise you're pretraining on noise.

---

## 3. Practical integration with TorchRL SAC

### 3.1 Windowed observations

- **Don't store `[N, W, F]` windows in the replay buffer.** At 1M transitions, N=10, W=63, F=4 in float32, that's about 10 GB for `obs` and the same again for `next`.
- **Do store indices.** Precompute a feature panel `P: [T, U, F]` once (U is the universe size). Store `date_idx` and `ticker_ids: [N]` in the observation, and the weights as now.
- Gather windows inside the model with a first `TensorDictModule`: `P[date_idx-W+1 : date_idx+1, ticker_ids]`, vectorised with `unfold` or with advanced indexing on a precomputed `[T, W]` index. `next.date_idx = date_idx + 1` keeps the next window correct automatically.
- The buffer stays tiny. The gather costs only microseconds compared with the network forward pass.
- Keep the panel strictly causal: compute features at t from data up to t, and normalise using only training-period statistics.

### 3.2 Recurrent policies with off-policy replay

- R2D2 (Kapturowski et al. 2019, https://openreview.net/forum?id=r1lyTjAqYX) needs stored hidden states, sequence sampling (TorchRL `SliceSampler`), burn-in and masking.
- Ni et al. 2022 (https://arxiv.org/abs/2110.05038) show recurrent SAC can work but is sensitive to implementation details.
- Daily markets are close to Markov once you include a long enough window plus slow features (such as 252-day returns and volatility). A fixed window gives you an approximately Markov state with ordinary transition replay and no extra machinery. Recurrence is a bad trade here.

### 3.3 Sharing the encoder between actor and critic

- **Convention.** SAC-AE (Yarats et al. 2019, https://arxiv.org/abs/1910.01741) and DrQ (Kostrikov et al. 2020, https://arxiv.org/abs/2004.13649) train the encoder **through the critic only**. The actor uses `h.detach()`, and the target critic has an EMA copy of the encoder.
- **What TorchRL actually does** (checked in the installed `torchrl/objectives/common.py`, `convert_to_functional`, lines ~516–570, and the `compare_against=policy_params` calls in `sac.py`):
  - Critic parameters that are also actor parameters get a **detached `.data` expansion** across the Q ensemble.
  - So a module shared naively is trained **by the actor loss only**. That's the opposite of SAC-AE.
  - Critic parameters that are *not* shared are cloned and re-initialised for each of the K Q-networks.
- **Recommendation:**
  - Start with **separate encoders** for actor and critic. It's simple, correct, and roughly doubles encoder compute.
  - Each Q-network in the ensemble gets its own encoder for free, which also adds diversity.
  - Only implement SAC-AE-style sharing if profiling shows the encoder dominates training time. That means custom loss wiring: pass a detached `h` to the actor.

### 3.4 Normalisation and stability

- **Inputs.** Divide returns by an EWMA volatility estimate (as in DMN). This matters most for an ETF-agnostic model: bond ETFs and equity ETFs then look the same to the network. Clip to about ±5. A rank or z-score across ETFs at each date is also cheap and robust.
- **Networks.**
  - Use LayerNorm with pre-LN residual MLP blocks (SimBa, Lee et al. 2024, https://arxiv.org/abs/2410.09754), which reliably stabilises SAC critics.
  - CrossQ (Bhatt et al. 2024, https://arxiv.org/abs/1902.05605) uses BatchNorm and drops the target network, but it's more fragile with shifting replay data.
  - Use LayerNorm before attention.

### 3.5 CPU cost estimates

These are my rough estimates relative to your current ~16 s per epoch, for batch 512, N≈10, W≈63, and widths of 64–128. Measure them yourself.

| Encoder / mixer | Relative cost per epoch | Notes |
|---|---|---|
| Current per-ETF MLP plus mean pool | 1× | |
| Flat window → MLP (iTransformer-style embedding) | ~1.2–1.5× | input dimension W·F |
| + self-attention mixer, 1–2 layers, 4 heads | ~1.5–2.5× | sequences of N≈10 are trivial |
| Conv1d / dilated TCN, 3 layers | ~2–4× | |
| Patch Transformer (patch 8 gives ~8 tokens) | ~3–6× | |
| GRU over 63 steps | ~5–15× | sequential, bad on CPU |
| Critic ensemble K=10 instead of 2 | +~2–4× | critic dominates |

---

## 4. Recommended experiment ladder (simplest first)

**Step 0: evaluation harness (no new model).**
- Baselines: 1/N rebalanced, buy and hold, and the current model.
- At least 5 seeds per config; report the mean and standard deviation of evaluation Sharpe, maximum drawdown and turnover, after costs.
- Track how many configs you've tried so you can deflate the Sharpe.
- Without this, every later step is noise. *Tests:* is there anything to beat?

**Step 1: features (current architecture, ~1×).**
- Returns over 1, 5, 21, 63, 126 and 252 days, each divided by volatility.
- EWMA volatility at 2 horizons.
- MACD-style trend signals.
- Optionally the same features demeaned across ETFs at each date.
- *Tests:* is the bottleneck information or architecture? **This is my bet for the biggest single gain.**

**Step 2: stability (~1–1.5×).**
- LayerNorm and residual MLP blocks; critic ensemble K=5.
- Seed-ensemble evaluation.
- *Tests:* variance reduction, so later comparisons can be trusted.

**Step 3: attention mixer across ETFs (~1.5–2.5×).**
- Replace mean-pool context with 1–2 self-attention layers plus a cash token, in both actor and critic.
- *Tests:* does relative information between ETFs help? (Supported by AlphaStock and Poh et al.)

**Step 4: raw window with a flat MLP encoder (~1.5×), using the index-gather replay from §3.1.**
- Raw volatility-scaled daily returns, W=63, on top of the Step 1 features.
- *Tests:* is there information in the raw path beyond the hand-built features?
- If not, stop moving up the temporal-encoder ladder.

**Step 5: supervised signals (~1.1×).**
- Either a two-stage ridge or LightGBM forecast of forward return and volatility as extra features, or an auxiliary prediction head on the encoder.
- Check out-of-sample information coefficient on the evaluation split *first*. It's a cheap go/no-go for any temporal modelling.

**Step 6: Conv1d / TCN encoder (~2–4×).** Only if Step 4 or 5 showed raw-path information. *Tests:* do local temporal filters help (EIIE, DLSA)?

**Step 7: GRU or patch-Transformer encoder (~3–15×).** Only if Step 6 beats Step 4 across seeds. Low prior.

**Skip** (with reasons):
- Recurrent policies with R2D2: complexity, Markov window suffices.
- Mamba: no long sequences here.
- GNNs on correlation graphs: attention covers them.
- Mixture of experts: too little data for gating.
- Foundation models: weak on daily returns.
- Making everything end-to-end before the supervised check passes.

### Swappable module interface

```python
class Encoder(nn.Module):          # per ETF, shared weights over ETFs
    out_dim: int
    def forward(self, x: Tensor) -> Tensor: ...   # [..., N, W, F] -> [..., N, D]
# impls: LastStepMLP (W=1, today's behaviour), FlatMLP, Conv1dEncoder, GRUEncoder, PatchTransformer
# each reshapes [..., N, W, F] -> [B*N, W, F] internally and back

class Mixer(nn.Module):            # must be permutation-equivariant over N
    def forward(self, h: Tensor, cash: Tensor, mask: Tensor | None = None) -> Tensor: ...
    # [..., N, D], [..., 1] -> [..., N, D]
# impls: MeanPoolConcat (today's context), SelfAttention (nn.TransformerEncoder, no pos-enc, cash token)

class PerETFActor(nn.Module):      # encoder -> +weight -> mixer -> head -> [..., 2N]
class PerETFCritic(nn.Module):     # encoder -> +weight,+action -> mixer -> mean-pool -> +cash -> Q
```

- Build these from config, Hydra-style: `encoder: {name: flat_mlp, window: 63, ...}`, `mixer: {name: attention, layers: 1}`.
- With `LastStepMLP` and `MeanPoolConcat`, today's model is a special case. Write one test that checks this.
- Write one test that checks permutation equivariance: shuffle the ETFs and the outputs shuffle the same way.

---

I didn't benchmark any architecture on your code; the CPU cost multipliers are estimates. I didn't read the full text of Sood et al. 2026 or the foundation-model papers beyond their abstracts. Before sharing an encoder between actor and critic, check the TorchRL gradient behaviour in §3.3. It's easy to miss and would silently break SAC-AE-style training.
