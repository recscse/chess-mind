# Future-state learning experiment

> Status: implementation scaffold. Direct and adversarial modes exist in `src/chess_mind/future.py`. No measured superiority or novelty is claimed.

## 1. What problem are we investigating?

A chess agent must choose an action from the current state. Instead of predicting a move directly, this experiment explicitly constructs the resulting legal boards, encodes them with a shared trainable network and compares two ways of scoring actions.

- **Direct:** score the immediate successor.
- **Adversarial:** score the opponent's strongest reply under the learned evaluator.

The chess rules are supplied by python-chess, not learned by the network. The alpha-beta teacher is implemented separately in `search.py`.

## Visual architecture atlas

![Chess Mind future-state architecture: legal transition, tensor encoding, neural evaluator and adversarial backup](diagrams/future-state-architecture.svg)

[Open the full-size editable SVG](diagrams/future-state-architecture.svg)

The atlas uses illustrative positions and scores; it does not depict measured model performance. Chessboards show relevant pieces only. Neural connections and feature planes are representative subsets, not the full computation.

## 2. End-to-end data flow

```mermaid
flowchart TD
 S["Current board S"] --> L["Enumerate legal actions A(S)"]
 L --> A["Apply move A: S_A = T(S,A)"]
 L --> B["Apply move B: S_B = T(S,B)"]
 L --> C["Apply move C: S_C = T(S,C)"]
 A --> E["Shared neural encoder and value head"]
 B --> E
 C --> E
 E --> V["White-relative scalar value"]
 V --> D["Direct: select best immediate successor"]
 V --> R["Adversarial: evaluate all legal opponent replies"]
 R --> M["Opponent min/max backup"]
 M --> O["Select best backed-up action"]
 D --> O2["Direct action"]
 O --> O3["Adversarial action"]
```

A, B and C are illustrative candidate labels, not fixed chess moves. All legal actions are generated in the actual code. There is no separate decoder in this implementation: the scalar value head produces a score, and legal-action ranking selects the move.

## 3. Mathematical vocabulary

| Symbol | Meaning |
|---|---|
| S | Current chess board, including rule state in the environment |
| A(S) | Set of legal actions from S |
| a | One legal move |
| T(S,a) | Exact chess transition after applying a |
| S' | Successor state T(S,a) |
| b | Legal opponent reply |
| S'' | Second successor T(T(S,a),b) |
| E(S) | 18-plane tensor representation |
| theta | Trainable network parameters |
| V_theta(S) | White-relative scalar prediction in [-1,1] |
| Q(S,a) | Score assigned to a candidate action |
| tau | Positive softmax temperature |

### Example: one transition

From the initial position, White can legally play e2e4. Applying it produces a board with a White pawn on e4 and Black to move.

```text
S = initial board
a = e2e4
S' = T(S, a)
turn(S') = Black
```

The network receives the encoded S', not the UCI move string. This is a conceptual example, not a measured evaluation.

## 4. State representation

The existing environment returns a float32 tensor with shape (18, 8, 8), plus separate metadata.

```mermaid
flowchart LR
 P["12 piece planes"] --> X["18 x 8 x 8 tensor"]
 T["1 side-to-move plane"] --> X
 C["4 castling-right planes"] --> X
 E["1 en-passant plane"] --> X
 X --> F["Flatten to 1152 features"]
 M["Clocks, history and FEN metadata"] -. "not network input" .-> X
```

Rows represent ranks 1 through 8; columns represent files a through h. Piece planes are White pawn through king, then Black pawn through king. The side and castling planes are constant across the board. The en-passant plane marks the target square if present.

**Limitation:** clocks and repetition history are not part of the neural input. Exact terminal detection uses the board object and its history where available. The neural representation alone cannot distinguish all rule-relevant states.

## 5. Shared neural encoder

The current model is a dense MLP, not a CNN or transformer.

```mermaid
flowchart LR
 X["Input x<br/>1152"] --> W["Dense layer<br/>1152 x 32"]
 W --> H["tanh<br/>32 hidden values"]
 H --> V["Dense layer<br/>32 x 1"]
 V --> O["tanh<br/>scalar in [-1,1]"]
```

Let x be the flattened tensor:

```math
h = \tanh(Wx + b)
```

```math
V_\theta(S) = \tanh(v^\top h + c)
```

| Parameter | Shape | Count |
|---|---:|---:|
| W | 32 x 1152 | 36,864 |
| b | 32 | 32 |
| v | 32 | 32 |
| c | scalar | 1 |
| **Total** | | **36,929** |

The default hidden size is 32; the constructor permits a different size. Initial weights are sampled with a seeded NumPy generator. Biases start at zero. The output is a score, **not a calibrated probability of winning**.

## 6. Direct action scoring

For every legal action a:

```math
Q_{\mathrm{direct}}(S,a)=V_\theta(T(S,a))
```

In words: apply the candidate move, then ask the network to evaluate the resulting board.

```mermaid
flowchart TD
 S["Current board"] --> A["Candidate A"]
 S --> B["Candidate B"]
 S --> C["Candidate C"]
 A --> VA["Shared network: +0.3"]
 B --> VB["Shared network: +0.8"]
 C --> VC["Shared network: -0.2"]
 VA --> R["White selects largest value"]
 VB --> R
 VC --> R
```

The scores above are invented solely to illustrate ranking. If White is to move, B wins. If Black is to move, the selection rule reverses. Terminal states bypass the neural evaluator and return exact +1, 0 or -1.

## 7. Opponent-aware action scoring

For a nonterminal successor, enumerate all legal opponent replies. The opponent is assumed to choose the reply most favorable to itself.

For White at the root:

```math
Q_{\mathrm{adv}}(S,a)=\min_{b\in A(T(S,a))}V_\theta(T(T(S,a),b))
```

For Black at the root:

```math
Q_{\mathrm{adv}}(S,a)=\max_{b\in A(T(S,a))}V_\theta(T(T(S,a),b))
```

```mermaid
flowchart TD
 S["White to move"] --> A["Candidate A"]
 S --> B["Candidate B"]
 A --> A1["Black reply 1: -0.9"]
 A --> A2["Black reply 2: +0.6"]
 B --> B1["Black reply 1: +0.3"]
 B --> B2["Black reply 2: +0.5"]
 A1 --> MA["Black chooses min = -0.9"]
 A2 --> MA
 B1 --> MB["Black chooses min = +0.3"]
 B2 --> MB
 MA --> R["White selects max: B"]
 MB --> R
```

This example is illustrative. The actual implementation evaluates all legal replies, not just two. If a candidate ends the game, the exact terminal score is used immediately.

The min/max operator is classical. The learned part is the shared successor evaluator. At ties, the selected reply depends on iteration order; hard selection sends gradient through one chosen reply.

## 8. Training: where the target comes from

The existing alpha-beta engine acts as a teacher. For each root action, it searches the child board at a configurable depth.

```mermaid
flowchart LR
 S["Training board"] --> A["All legal actions"]
 A --> T["Exact child boards"]
 T --> AB["Alpha-beta teacher"]
 T --> NN["Trainable future ranker"]
 AB --> Q["Target distribution q"]
 NN --> P["Predicted distribution p"]
 Q --> L["Cross-entropy loss"]
 P --> L
 L --> G["Gradients and parameter update"]
 G -.-> NN
```

Teacher depth counts the root action and must be at least 1. The child is searched at depth minus one. Non-mate search scores use tanh(score / 400); mate scores map to ±1. This scale is an experimental default, not a calibrated probability. Nonterminal horizon evaluations are approximate; the teacher is not ground truth.

Let s_i be a teacher score and r_i the predicted action score. Let sigma be +1 for White to move and -1 for Black to move.

```math
q_i=\frac{\exp(\sigma s_i/\tau)}{\sum_j\exp(\sigma s_j/\tau)}
\qquad
p_i=\frac{\exp(\sigma r_i/\tau)}{\sum_j\exp(\sigma r_j/\tau)}
```

Subtracting the maximum logit before exponentiation gives the same distribution and improves numerical stability. The implementation rejects nonpositive temperature.

The group loss is:

```math
L=-\sum_i q_i\log p_i
```

And the parameter update is:

```math
\theta_{t+1}=\theta_t-\eta\nabla_\theta L
```

The implementation calculates gradients explicitly in NumPy. In adversarial mode, the selected reply is treated as fixed during that update; gradients do not propagate through the discrete selection operation.

## 9. Reproducible comparison

A minimal hand-authored smoke benchmark is available via `python -m chess_mind.benchmark --epochs 10 --depth 1` (add `--adversarial` for reply backup). It uses two training and two distinct evaluation positions. It reports before/after teacher-best move agreement and training loss as JSON. These four tactical fixtures are not a representative dataset and cannot establish generalization or playing strength. The benchmark currently has no checkpoint persistence, full-game evaluation, or matched-compute comparison.


Train two separately initialized instances with the same seed, hidden size, training boards, teacher depth, learning rate and temperature. Use game-level disjoint training and evaluation positions.

| Measurement | Purpose |
|---|---|
| Held-out move agreement with deeper teacher | Ranking quality |
| Tactical fixtures | Forced-move correctness |
| Complete-game W/D/L | Practical playing behavior |
| Neural evaluation count | Computational cost |
| Wall-clock time | Latency |
| Multiple seeds | Variability |

Equal training examples do not imply equal inference computation. Report both unconstrained results and comparisons under matched neural-evaluation or time budgets.

## 10. Implemented versus proposed

| Component | Status |
|---|---|
| Legal transitions and 18-plane encoding | Implemented |
| Shared NumPy MLP | Implemented |
| Direct and one-reply adversarial scoring | Implemented |
| Search-teacher group loss and gradients | Implemented |
| Automated dataset and benchmark runner | Not implemented |
| CNN, transformer, separate decoder | Not implemented |
| Smooth or learned opponent aggregation | Proposed |
| Empirical strength or novelty | Not established |

## 11. Research questions

1. Does explicit adversarial backup improve held-out ranking compared with direct evaluation?
2. How much additional inference cost does it impose?
3. Does training through selected replies generalize to tactical positions?
4. Can a normalized smooth aggregator improve gradient behavior without introducing branching-factor bias?

A soft minimum candidate is:

```math
\operatorname{softmin}_\tau(V)=-\tau\log\sum_i\exp(-V_i/\tau)
```

This is **not implemented**. Its unnormalized value changes with the number of replies, so normalized variants must be tested before interpreting results.

## Source map

- [Environment and tensor encoding](../src/chess_mind/environment.py)
- [Alpha-beta teacher](../src/chess_mind/search.py)
- [Future ranker and training](../src/chess_mind/future.py)
- [Experimental tests](../tests/test_future.py)
- [Architecture overview](architecture.md)
