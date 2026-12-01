# Task-Aware Visual Compression for Bandwidth-Limited Edge-Cloud Robot Control

*Working draft. Stage 1 (visual policy) is implemented and evaluated; Stage 2
(learned patch selection) is not yet implemented. Section 6 states precisely
what is and is not supported by evidence.*

---

## 1. Problem Formulation

### 1.1 Setting

A mobile manipulator must catch an object thrown at it. The control policy runs
in the cloud: the robot cannot host it, and every camera frame must cross a
rate-limited uplink. At 224×224 and 25 Hz an uncompressed stream is 30 Mbps,
which is not available on a shared vehicular or industrial link.

The task-relevant signal is extremely sparse. At release the object occupies 16
of 50,176 pixels — 0.03% of the frame (Table 2). This is the asymmetry the
system exploits: a general-purpose codec allocates bits to perceptual quality
over the whole image, whereas the policy needs only the pixels that determine
its action.

### 1.2 Variables

Control runs at 25 Hz; an episode lasts 2.5 s (≈63 control steps). At step $t$:

- $I_t \in \mathbb{R}^{224 \times 224 \times 3}$ — head camera image, available
  at the edge;
- $s_t \in \mathbb{R}^{30}$ — privileged state, partitioned into
  $s_t^{\mathrm{p}} \in \mathbb{R}^{24}$ (proprioception: base velocity,
  end-effector pose and velocity, hand joints) and
  $s_t^{\mathrm{o}} \in \mathbb{R}^{6}$ (object position and velocity relative
  to the arm base);
- $a_t \in \mathbb{R}^{18}$ — action (base 2, arm 4, hand 12).

### 1.3 System

Two models sit on opposite sides of the link:

| Model | Location | Input | Output |
|---|---|---|---|
| **Decision model** $\pi$ | cloud | received patches + proprioception | $a_t$ |
| **Selector** $S$ | edge | full image $I_t$ | which patches to transmit |

Because $\pi$ runs in the cloud, **both** the selected patches and
$s_t^{\mathrm{p}}$ must be uplinked. Proprioception costs 96 B/frame against
roughly 3 kB for the image at the operating points considered here, so the image
channel dominates — but it is not free. Sparsifying the state channel reuses our
prior `StateMaskNet` and is out of scope.

Beyond bandwidth, the selector's output is an *importance map*: it states which
part of the image the policy actually uses. This is a property of the
architecture rather than a post-hoc saliency estimate.

### 1.4 Objective

$$\min_{\theta}\ \mathbb{E}[B(\theta)]
\quad \text{subject to} \quad
\mathrm{SR}_{\text{teacher}} - \mathrm{SR}(\theta) \le \epsilon ,$$

with $B$ the uplink bytes per frame, $\mathrm{SR}$ the catch success rate, and
$\epsilon = 0.05$. Stating the goal as a constrained minimization rather than
"match the teacher's actions" is what makes the budget $K$, the loss weights and
the wire format decidable.

### 1.5 Scope of this draft

This draft covers the decision model. The selector is deliberately gated on it:
the selector's training objective is "keep the action unchanged when patches are
removed," which is vacuous while the unrestricted policy itself fails the task.

---

## 2. Method

### 2.1 Two variants

| Variant | Decision model predicts | Downstream |
|---|---|---|
| **V1** (evaluated here) | $\hat{s}^{\mathrm{o}}_t \in \mathbb{R}^{6}$ | spliced into $s_t$, then a **frozen** teacher $\pi_T$ |
| V2 (implemented, untrained) | $a_t \in \mathbb{R}^{18}$ | end to end |

V1 isolates the failure mode in perception: the controller is the teacher that
already achieves 0.813, so any degradation is attributable to
$\hat{s}^{\mathrm{o}}$. We rely on this diagnostic property throughout.

### 2.2 Tokenization and encoder

$I_t$ is divided into $N = (224/P)^2 = 196$ patches with $P = 16$. Let
$\mathcal{K}_t$ be the transmitted index set, $|\mathcal{K}_t| = K$. For
$i \in \mathcal{K}_t$:

$$z_i = W_e\,\mathrm{vec}(I_t[i]) + e_{\mathrm{pos}}[i],
\qquad
[c_t; \{h_i\}] = \mathrm{Enc}\big([\mathrm{CLS}; \{z_i\}_{i \in \mathcal{K}_t}]\big),$$

with $\mathrm{Enc}$ a 4-layer pre-norm Transformer ($d{=}128$, 4 heads, MLP
ratio 2, GELU).

A transformer rather than a CNN is required by the setting, not preferred for
convenience. The receiver holds an arbitrary *subset* of patches. A CNN needs a
dense grid, so missing patches must be zero-filled, which both fabricates edges
and makes "not transmitted" indistinguishable from "genuinely dark." A
transformer consumes exactly the tokens it was given together with their
positional codes, and its cost falls linearly with $K$ — so saving bandwidth
also saves cloud compute.

### 2.3 Heatmap localization head

Regressing coordinates from the pooled CLS feature is a poor fit here: the
object spans 2–6 px (Table 2) while global pooling discards precisely the
spatial detail needed, and we measured ≈10 px of localization error with that
design. We instead score tokens and take a soft-argmax:

$$w_i = \mathrm{softmax}_i(W_s h_i), \qquad
\delta_i = \tfrac{P}{2}\tanh(W_o h_i),$$

$$\hat{u}_t = \sum_{i \in \mathcal{K}_t} w_i\big(\mathrm{center}(i) + \delta_i\big),
\qquad
\hat{d}_t = \sum_{i \in \mathcal{K}_t} w_i\,\mathrm{softplus}(W_d h_i),$$

with visibility $\hat{v}_t = \sigma(W_v c_t)$. The distribution $\{w_i\}$ is a
per-patch importance map, available as a geometric prior for the selector.

### 2.4 Receiver-side recurrence

A single frame determines position but not velocity, and velocity error
dominates the measured failure (Section 4.2). We therefore filter over time:

$$\phi_t = [\,c_t;\ \hat{u}_t/R - 0.5;\ \hat{d}_t;\ \hat{v}_t\,] \in \mathbb{R}^{132},
\qquad
g_t = \mathrm{GRU}(\phi_t, g_{t-1}),
\qquad
\hat{s}^{\mathrm{o}}_t = \mathrm{MLP}(g_t),$$

with hidden size 192. **The recurrence is placed on the receiving side and
therefore costs no bandwidth** — the history is already in the cloud. Stacking
frames at the sender would instead multiply the uplink.

For V1 the action is $\hat{a}_t = \pi_T(\mathrm{splice}(s_t,
\hat{s}^{\mathrm{o}}_t))$, replacing only dimensions 12–17 of the *normalized*
state. Normalized space matches the scale the teacher was trained on and avoids
conflating a physical zero with the data mean. $\pi_T$ is frozen throughout;
gradients pass through it to the visual model.

### 2.5 Training objective

$$\mathcal{L} = \mathcal{L}_{\mathrm{act}}
+ \lambda_b \mathcal{L}_b
+ \lambda_{uv}\mathcal{L}_{uv}
+ \lambda_p \mathcal{L}_p
+ \lambda_v \mathcal{L}_v$$

| Term | Definition | Weight |
|---|---|---:|
| $\mathcal{L}_{\mathrm{act}}$ | group-wise MSE between $\hat{a}$ and the teacher's deterministic mean, summed over base/arm/hand | 1.0 |
| $\mathcal{L}_b$ | MSE on $\hat{s}^{\mathrm{o}}$ in normalized space | 1.0 |
| $\mathcal{L}_{uv}$ | smooth-L1 on $\hat{u}/R$ against the projected ground truth, visible frames only | 5.0 |
| $\mathcal{L}_p$ | cross-entropy over the ground-truth patch index, **only when that patch was transmitted** | 0.5 |
| $\mathcal{L}_v$ | visibility BCE | 0.1 |

The pixel target $u^\ast$ is obtained by analytic pinhole projection of the
object's 3D pose; cross-checked against segmentation rendering, the maximum
discrepancy is **0.83 px**, so no second render is needed during collection.
$\mathcal{L}_{uv}$ is expressed in image fractions: in pixel units the term is
of order 40 and swamps an action loss of order 0.3.

### 2.6 Random patch dropout

Each training step draws $K' \sim \mathcal{U}\{4,\dots,196\}$, independently per
sample. This serves two purposes that we verified do not conflict:

1. **Prerequisite for the selector.** A policy trained only on complete images
   has never seen holes; its output moves sharply for any removal, and the
   selector search degenerates to keeping everything.
2. **Regularization.** Ablating the augmentation causes overfitting from epoch
   39 onward, ending 21% worse than its own optimum, with lower closed-loop
   success (0.090 vs 0.110).

### 2.7 Optimization

AdamW (lr $3\times10^{-4}$, weight decay $10^{-4}$), cosine schedule, gradient
clipping at 1.0, bf16 autocast with `torch.compile` (measured **3.37×**
end-to-end). The recurrent model is batched by *episode* (6 per batch, padded
and masked, full-sequence BPTT). Training stops on validation patience (40).

Early stopping is a correctness requirement, not an efficiency measure: a fixed
epoch budget previously halted a model while its validation loss was still
descending (0.1525 at epoch 60 versus 0.0802 at convergence, epoch 298), and an
architectural conclusion drawn from that checkpoint had to be withdrawn.

---

## 3. Experimental Setup

### 3.1 Environment and throughput

| Quantity | Value |
|---|---|
| Control rate / step | 25 Hz / 40 ms |
| Render cost, 224×224 RGB | 1.02 ms/frame |
| Throughput, 4 envs + rendering | 3,304 episodes/hour |
| Hardware | RTX 5070 Laptop (8 GiB); 1.4–2.5 GiB used in training |

**Table 2.** Object size in the policy's input, by range (segmentation ground truth).

| Distance to camera | px at 112² | bbox | px at 224² |
|---:|---:|---|---:|
| 2.54 m (release) | 4 | 2×2 | 16 |
| 1.75 m | 6 | 2×3 | 20 |
| 1.35 m | 16 | 4×4 | 48 |
| 0.66 m (at catch) | 48 | 6×8 | 192 |

### 3.2 Datasets

Rollouts of the frozen privileged teacher, recording image, state, teacher
action, and the object's projected pixel position.

| Split | Frames | Episodes | Envs | Construct seed | Teacher SR |
|---|---:|---:|---:|---|---:|
| train | 100,000 | 1,660 | 8 | 4242 | 0.789 |
| val | 10,000 | 161 | 8 | 4242 | 0.789 |

The object is visible in 85.8% / 85.5% of frames.

### 3.3 Fixed-episode evaluation

**Seeding the RNG is not sufficient for paired comparison, and not even
sufficient for an unbiased single estimate.** The environment injects
observation noise at every step through the global stream; the number of draws
an episode consumes depends on its length, which depends on policy behaviour.
Consequently the outcome of one episode perturbs the parameters of the next, and
episodes are not i.i.d. Three nominally identical measurements of the teacher
gave 0.670, 0.813 and 0.900 before this was fixed.

We therefore give each episode a dedicated `RandomState`, seeded from a fixed
queue, driving the throw parameters, PID gains and gravity. Replaying a seed
reproduces a trajectory **bit-for-bit** (max deviation 0.0e+00) regardless of
the global stream.

A second, independent source must also be pinned: object shape and size are
drawn **at environment construction**, once per worker. Train and validation
splits built with different construction seeds are *not the same task*. We fix
the construction seed for both and verify that the recorded object geometry
matches element-wise (8 workers, 8 object types).

### 3.4 Success criteria

The environment's original metric counts `truncated` (surviving to the time
limit) as success; its actual meaning is "the object never hit the floor and the
base never collided." We report three quantities and use the strictest as the
headline:

| Symbol | Definition |
|---|---|
| `touch_rate` | the hand contacted the object at some point |
| `success_loose` | `truncated` |
| **`success_strict`** | `touch_rate` ∧ `truncated` |

### 3.5 Statistics

300 fixed episodes per arm with Wilson 95% intervals. Three caveats, stated
because they bound what the present numbers can support:

1. Detecting $\Delta = 5$ pp at $p \approx 0.81$ ($\alpha=0.05$, power 0.8)
   requires ≈1,100 episodes per arm. With 300 we can resolve roughly 10 pp.
2. Paired comparison should use McNemar's test; per-episode outcomes are not yet
   persisted, so we report overlapping intervals rather than paired $p$-values.
3. The intervals understate uncertainty with respect to object geometry, which
   is a per-worker constant: for that factor the effective sample size is the
   number of workers, not the number of episodes.

---

## 4. Results

### 4.1 Closed-loop performance

**Table 3.** Fixed 300-episode set, identical episodes across arms.
Patch budget $K$ selected **uniformly at random** (the learned selector is not
yet implemented), so these rows are a lower bound for any selection policy.

| Model | $K$ | Bytes/frame | `success_strict` | Position RMSE | Velocity RMSE |
|---|---:|---:|---|---:|---:|
| Privileged teacher | — | 120 | **0.813** [0.765, 0.853] | — | — |
| Feedforward (heatmap) | 196 | 150,528 | 0.110 [0.079, 0.150] | 0.114 m | — |
| Feedforward | 32 | 24,608 | 0.027 [0.014, 0.052] | 0.365 m | — |
| Feedforward | 8 | 6,152 | 0.003 [0.001, 0.019] | 0.529 m | — |
| **Recurrent** | 196 | 150,528 | **0.143** [0.108, 0.188] | **0.100 m** | **0.372 m/s** |
| **Recurrent** | 32 | 24,608 | **0.117** [0.085, 0.158] | 0.147 m | 0.472 m/s |
| Recurrent | 8 | 6,152 | 0.047 [0.028, 0.077] | 0.253 m | 0.678 m/s |
| Recurrent | 4 | 3,076 | 0.027 [0.014, 0.052] | 0.328 m | 0.716 m/s |

**Robustness to sparsity is the result that matters for the overall system.**
Compressing to one sixth of the bandwidth ($K: 196 \to 32$) costs the
feedforward model 75% of its success but the recurrent model only 18%. Since
the selector must operate at small $K$, a policy that remains usable there is a
precondition for the second stage.

Two honest qualifications. First, the full-image comparison (0.143 vs 0.110) has
overlapping intervals and is **not established**; the robust differences are at
$K{=}32$ and in the error metrics, which are estimated over $10^4$ frames.
Second, both numbers are far below the teacher.

### 4.2 Where the error lives

Velocity, not position, dominates. Injecting Gaussian noise of matched magnitude
into the *true* state and running the frozen teacher gives 0.56 success at
$\sigma_{\mathrm{pos}} = 0.10$ m with exact velocity, but 0.07 once
$\sigma_{\mathrm{vel}} = 0.82$ m/s is added — the regime the early models
occupied. (This sweep predates the fixed-episode protocol and is reported as
indicative only; its low-noise end is contaminated by episode-set variation.)

Training the recurrence to convergence reduced velocity error monotonically:
0.75 → 0.566 (stopped early) → 0.372 m/s.

**Table 4.** Train/validation gap, identical conditions (full image).

| | Position RMSE | Velocity RMSE |
|---|---:|---:|
| Train | 0.060 m | 0.279 m/s |
| Validation | 0.068 m | 0.421 m/s |
| Gap | 13% | **51%** |

Position generalizes; velocity does not. Position is directly observable in a
single frame, whereas velocity is integrated by the GRU, whose effective sample
size is the number of *episodes* — 331 at the time of this measurement. This
diagnosis motivated the move to 1,660 episodes. *Caveat:* it was computed on
data whose train and validation splits used different construction seeds, i.e.
different objects; it must be repeated on the corrected datasets.

### 4.3 Codec baseline

The competitor under a fixed, reliable, per-frame budget is not random selection
but a standard video codec. H.264, 224×224, 48-frame trajectory:

**Table 5.** Contrast of the object against its surround in the red channel
(25.1 uncompressed).

| CRF | Bytes/frame | Contrast after decode |
|---:|---:|---:|
| 18 | 779 | 9.4 |
| 28 | 239 | 5.9 |
| 34 | 135 | 0.7 |
| 40 | 91 | −4.3 |

At ≈770 B/frame — visually near-lossless — the codec has already lost 62% of the
object's contrast; by 135 B/frame the object is numerically indistinguishable
from the background. Transmitting one raw patch at comparable cost preserves it
exactly. This is the falsifiable core of the task-aware compression claim, and
it holds: a codec spends its bits on perceptual quality of the whole frame,
while the only thing that matters here is a 4-pixel high-frequency object, which
is the first thing such a codec discards.

**A claim we tested and must not make:** codec bitrate does *not* explode with
background complexity. At fixed quality it grows only 1.2–1.3× across our three
scenes (239 / 306 / 284 B/frame), because motion compensation handles a static
background with a few moving rigid bodies efficiently.

### 4.4 Ablations

| Ablation | Result |
|---|---|
| Patch size 8 instead of 16 (784 tokens) | Worse (val 0.2297 vs 0.2203) and 4.8× slower; signal dilution is not the bottleneck |
| Disable random patch dropout | Overfits from epoch 39; 21% worse than its own optimum; closed-loop 0.090 vs 0.110 |
| Coordinate regression instead of heatmap | Closed-loop position error 0.348 m vs 0.114 m |
| Stop recurrent training at 60 epochs | val 0.1525 vs 0.0802; closed-loop 0.070 vs 0.143 |

---

## 5. Implementation

| Component | File |
|---|---|
| Teacher loading, camera, analytic projection | `visual_common.py` |
| Data collection (disk-streamed, seedable construction) | `collect_visual_data.py` |
| Encoder, heatmap head, recurrent policy | `gym_dcmm/algs/ppo_dcmm/models_visual.py` |
| Training (frame-batched / episode-batched) | `train_visual_policy.py`, `train_visual_recurrent.py` |
| Closed-loop evaluation | `eval_visual_policy.py` |

Environment changes are additive only (`episode_seed`, `episode_seed_queue`,
`episode_rng`); the compiled model is unchanged at $nq{=}44$, $nv{=}42$,
$nu{=}31$.

Two implementation hazards cost us measurable time and are worth recording.
`gym.make_vec` constructs an `AsyncVectorEnv` whose workers each initialize
their own EGL context; with a camera attached this terminates the run and can
take down the host's graphics session — all scripts must use `SyncVectorEnv`.
And checkpoints saved from a `torch.compile`-wrapped module carry an
`_orig_mod.` prefix on every key, which silently breaks loading at evaluation
time.

---

## 6. Limitations and Status

**The decision model does not meet the acceptance threshold.** Full-image
success is 0.143 against a teacher at 0.813 — a 67 pp gap where the gate is
15 pp. We report this rather than a tuned subset of favourable numbers.

Not yet implemented:

| Item | Status |
|---|---|
| Selector (Stage 2) | Not implemented — deliberately gated on Stage 1 |
| DAgger for covariate shift | Not implemented |
| Per-episode outcomes for McNemar | Not implemented |
| Interpretability metrics (patch recall, counterfactual deletion) | Not implemented |
| Bandwidth→latency coupling | Not implemented |
| Multi-seed repetitions | Not done; architectural differences (≈0.02) are the same order as training noise (±0.01) |

The last row is the most serious threat to the architectural claims in
Section 4.4: with a single run per configuration, differences of that magnitude
cannot be separated from seed variance. Three seeds per configuration are
required before any of those comparisons is publishable.

Next steps, in order: retrain the recurrent model on the corrected 100k-frame
dataset; repeat the train/validation diagnosis now that objects match across
splits; introduce DAgger only if open-loop accuracy is adequate while closed-loop
performance still lags; begin the selector only after the Stage-1 gate is
cleared.
