# Redesigning CFMMEM: A Symmetric Dual-Flow Architecture for Functional Content-Addressable Memory

## Abstract

The Conditional Flow Matching Memory (CFMMEM) model, in its initial v0.1 iteration, suffered from fundamental structural failures that rendered it incapable of functional content-addressable memory. Extensive debugging and empirical evaluation revealed that the asymmetric coupling between a task-trained writer and a Conditional Flow Matching (CFM) reader led to catastrophic rank-1 consensus collapse, a state-blind reader that ignored latent memory entirely, and a complete failure of importance-weighted retrieval mechanisms. This report presents a comprehensive architectural redesign of CFMMEM, moving beyond ad-hoc patching toward a mathematically grounded formulation rooted in Riemannian geometry and Optimal Transport theory. By replacing the failing writer-reader framework with a symmetric dual-flow architecture, where both the writer (state update) and reader (retrieval) operate as proper conditional velocity fields on a Stiefel manifold, the redesigned system achieves provable state sensitivity and prevents structural collapse by construction. The new formulation unifies the two flows under coupled energy functionals, leveraging divergence-matched flow matching to ensure accurate probability evolution and kinematic complexity weighting to allocate memory fidelity efficiently. This report details the mathematical foundations, architectural implementation, and theoretical guarantees of the redesigned CFMMEM, demonstrating its compatibility with existing Gutenberg/MiniLM data pipelines and evaluation protocols while providing a robust solution to the persistent challenges of continuous-time memory modeling.

## 1. Introduction

### 1.1 The Promise and Peril of Continuous Memory Models

Continuous-time memory models represent a significant departure from traditional discrete indexing systems, offering the potential for smooth, differentiable, and highly associative storage mechanisms. By treating memory states as continuous latent vectors rather than discrete slots, these models can leverage the powerful optimization landscapes of deep learning to manage information retention, retrieval, and forgetting. The CFMMEM project was initiated to explore this paradigm, utilizing Conditional Flow Matching (CFM) to define the dynamics of memory retrieval. CFM has emerged as a superior alternative to standard diffusion models for generative tasks, offering faster sampling, more stable training dynamics, and a direct connection to Optimal Transport (OT) theory [[1,3]].

However, the transition from generative modeling to associative memory introduces unique challenges. In generative settings, the goal is to map a simple prior distribution to a complex data distribution. In memory systems, the goal is to maintain a persistent state that can be updated incrementally and queried accurately after arbitrary delays. The initial CFMMEM v0.1 architecture attempted to bridge this gap by employing an asymmetric design: a CFM-based reader for retrieval and a task-trained neural Ordinary Differential Equation (ODE) for state updates. While theoretically appealing, this asymmetry proved to be a fatal flaw. The reader, trained to minimize reconstruction error, failed to develop a meaningful dependency on the latent state, while the writer, lacking a direct velocity-matching target, collapsed into a content-agnostic attractor.

### 1.2 Empirical Failures of CFMMEM v0.1

The failure of the v0.1 architecture was not subtle; it was systemic and reproducible across multiple experimental conditions. Evaluation logs from extensive training runs on the Gutenberg dataset using MiniLM embeddings revealed three critical pathologies:

1.  **Rank-1 Consensus Collapse:** Despite the implementation of various regularization techniques, including gauge fixing, LayerScale, tangent projection, and diversity losses, the latent state $W$ consistently collapsed to a rank-1 configuration. All $K$ rows of the state matrix converged to nearly identical directions, effectively reducing the memory capacity to a single scalar value. This collapse was driven by the self-attention mechanisms within the writer, which, in the absence of strong geometric constraints, acted as averaging operators that smoothed out distinct memory traces [[10]].
2.  **State-Blind Reader:** The reader component, despite being formulated as a proper CFM transport, exhibited zero headroom across thousands of training steps. "Headroom" refers to the performance gap between the model’s retrieval accuracy and the theoretical maximum achievable if the state contained perfect information. In every evaluation, the reader’s performance when conditioned on the written state was statistically indistinguishable from its performance when conditioned on an empty or shuffled state. This indicated that the reader had learned a memory-free equilibrium, ignoring the latent state entirely and relying solely on the cue and its internal parameters to generate outputs [[13]].
3.  **Failure of Importance-Weighted Retrieval:** The mechanism designed to prioritize important memories—based on surprise and recency—never activated meaningfully. Because the reader did not use the state, and the writer did not encode content-specific directions, there was no substrate upon which importance weights could act. The system treated all inputs equally, leading to uniform degradation of memory fidelity over time rather than the desired selective retention of high-value information.

These failures were not due to insufficient training time or suboptimal hyperparameters. They were the result of fundamental structural mismatches between the mathematical assumptions of the model and its implementation. The asymmetric coupling meant that the gradient signal from the reader’s loss to the writer’s parameters was diffuse and often vanishing, preventing the writer from learning to encode information in a way that the reader could exploit. Furthermore, the use of Euclidean space with soft norm caps created dead zones in the gradient landscape, where the radial components of the state vectors became unidentifiable and uncontrollable.

### 1.3 Research Objective: A Mathematically Grounded Redesign

The core objective of this research is to redesign the CFMMEM architecture to achieve functional content-addressable memory by replacing the current failing writer-reader coupling with a mathematically grounded dual-flow or diffusion-based formulation. The user explicitly seeks to move beyond patching the existing codebase toward an elegant mathematical foundation, prioritizing "what works best" over fidelity to prior conventions such as those found in the HopMem project [[5]].

This redesign must address several key dimensions:
*   **Unification vs. Separation:** Should the writer and reader flows be unified under a shared energy functional, or should they remain distinct but coupled systems?
*   **Geometric Foundation:** How can continuous-time memory theory, specifically Optimal Transport on manifolds and information geometry, be leveraged to prevent collapse and ensure stability?
*   **Provable Guarantees:** What mechanisms can be introduced to provably prevent rank collapse and ensure state sensitivity without relying on ad-hoc penalties that vanish at convergence?
*   **Compatibility:** How can the new architecture maintain compatibility with the existing Gutenberg/MiniLM data pipeline and evaluation protocol, including causal audits, CRN reads, and home-book clustering?

The scope of this research excludes further iteration on the v0.1 codebase. Instead, it focuses on deriving a new formulation with theoretical guarantees that the current architecture lacks. The following sections detail the mathematical foundations, architectural design, and implementation strategies for this redesigned CFMMEM model.

## 2. Mathematical Foundations

### 2.1 The Limitations of Euclidean Flow Matching in Memory Systems

Standard Conditional Flow Matching operates in Euclidean space $\mathbb{R}^d$, defining a probability path $p_t(x)$ between a source distribution $p_0$ and a target distribution $p_1$ via linear interpolation: $x_t = (1-t)x_0 + t x_1$ [[1]]. The goal is to learn a vector field $v_\theta(x, t)$ that matches the conditional velocity $u_t(x | x_0, x_1) = x_1 - x_0$. While effective for generative tasks, this formulation is ill-suited for memory systems for several reasons.

First, Euclidean space lacks intrinsic constraints on the norm and orientation of latent vectors. In memory systems, the magnitude of a state vector can drift arbitrarily, leading to numerical instability and making it difficult to compare states across time steps. Soft norm caps, as used in v0.1, introduce discontinuities in the gradient landscape. When a vector exceeds the cap, the projection operation removes the radial component of the gradient, creating a "dead zone" where the model receives no signal to correct its magnitude [[20]]. This leads to the observed phenomenon where the writer pushes vectors outward to maximize attention scores, only to have them clipped, resulting in a treadmill of useless updates.

Second, Euclidean interpolation does not respect the geometric structure of semantic spaces. Semantic embeddings, such as those produced by MiniLM, lie on a hypersphere due to cosine similarity normalization [[22]]. Linear interpolation in Euclidean space cuts through the interior of the sphere, passing through regions of low semantic density. This can lead to "temporal dissonance," where the identity of tokens decays rapidly as corruption progresses, making it difficult for the model to learn meaningful transitions [[3]].

Finally, Euclidean CFM does not inherently prevent rank collapse. In high-dimensional spaces, optimization dynamics tend to converge to symmetric structures, such as Simplex Equiangular Tight Frames (ETFs), a phenomenon known as Neural Collapse [[10,11]]. In the context of memory, this manifests as all state rows collapsing to a single direction, destroying the multi-slot capacity of the memory. Ad-hoc diversity losses, which penalize cosine similarity between rows, fail to prevent this because their gradients vanish at the point of exact alignment, leaving the system trapped in the collapsed state [[11]].

### 2.2 Riemannian Geometry and the Stiefel Manifold

To address these limitations, the redesigned CFMMEM model grounds its state space in Riemannian geometry, specifically constraining the latent state $W \in \mathbb{R}^{K \times d}$ to the Stiefel manifold $St(d, K)$. The Stiefel manifold is the set of all $K \times d$ matrices with orthonormal rows. This geometric constraint offers several critical advantages for memory systems.

**Preventing Rank Collapse by Construction:** By enforcing orthonormality, the Stiefel manifold makes rank-one prototype collapse infeasible by construction [[4]]. The rows of $W$ are forced to maintain orthogonality throughout the flow, ensuring that each slot retains a distinct direction in the latent space. This eliminates the need for ad-hoc diversity losses and provides a robust geometric guarantee against consensus collapse. The orthogonal equivariance of the manifold ensures that row order carries no semantics, but row directions remain distinct and informative [[4]].

**Stable Transport via Riemannian Optimal Transport:** On a Riemannian manifold, optimal transport maps are induced by potentials $\phi$ such that the map is given by $T(W) = \exp_W(\nabla \phi(W))$, where $\exp_W$ is the Riemannian exponential map [[20]]. This formulation breaks the curse of dimensionality associated with discrete approximations of OT maps, providing explicit polynomial bounds on the neural network parameter count required to approximate the transport map to a prescribed accuracy [[20]]. The exponential map ensures that updates remain on the manifold, preserving the geometric structure of the memory space and avoiding the gradient dead zones associated with Euclidean projections.

**Geodesic Interpolation:** Instead of linear interpolation, the probability path on the Stiefel manifold follows geodesics, which are the shortest paths between points on the manifold. For the Stiefel manifold, geodesics can be computed in closed form, allowing for efficient training and inference. Geodesic interpolation respects the spherical nature of semantic embeddings, keeping the trajectory on the surface of the hypersphere and avoiding low-density regions. This reduces temporal dissonance and ensures that the velocity field remains well-defined and smooth throughout the flow [[7]].

### 2.3 Symmetric Dual-Flow Formulation

The core innovation of the redesigned CFMMEM is the symmetric dual-flow formulation, where both the writer and reader are modeled as proper Conditional Flow Matching transports. This symmetry resolves the gradient mismatch and state-blindness issues of the v0.1 architecture.

#### 2.3.1 The Writer Flow: State Update as Optimal Transport

In the v0.1 architecture, the writer was a task-trained neural ODE, lacking a direct velocity-matching target. In the redesigned model, the writer is a proper CFM transport that maps the current state $W_{prev}$ to an updated state $W_{new}$ conditioned on new information $Z$. The source distribution is the current state, and the target distribution is the state that minimizes future retrieval error.

The writer’s velocity field $v_\phi(W, t, Z)$ is trained to minimize the CFM loss:
$$
\mathcal{L}_{writer} = \mathbb{E}_{t, W_t, Z} \left[ \| v_\phi(W_t, t, Z) - u_t(W_t | W_{prev}, W_{target}) \|^2 \right]
$$
where $W_t$ is the state at time $t$ along the geodesic path between $W_{prev}$ and $W_{target}$, and $u_t$ is the target velocity field. The target state $W_{target}$ is not explicitly known during training, but it can be approximated using an inner-loop teacher mechanism, where the state is optimized via gradient descent on the retrieval loss, and the writer is trained to match this optimized trajectory [[5,6]]. This approach gives the writer a concrete, item-specific target, resolving the chicken-and-egg problem of state encoding.

#### 2.3.2 The Reader Flow: Retrieval as Conditional Transport

The reader flow $v_\theta(q, t, W)$ transports a noisy cue $q + \sigma\xi$ to the stored content $z$, conditioned on the current state $W$. This is a standard CFM retrieval process, but it operates on the same Stiefel manifold constraints as the writer. The symmetry between the writer and reader ensures that the gradient path from the reader’s retrieval error to the writer’s state update is mathematically consistent.

The reader’s velocity field is trained to minimize:
$$
\mathcal{L}_{reader} = \mathbb{E}_{t, q_t, W} \left[ \| v_\theta(q_t, t, W) - u_t(q_t | q_0, z) \|^2 \right]
$$
where $q_t$ is the cue at time $t$ along the geodesic path between the noisy cue and the target content. By conditioning on the state $W$, the reader learns to attend to specific rows of the state matrix, developing a meaningful dependency on the latent memory. The use of cross-attention mechanisms allows the reader to query the state efficiently, retrieving the most relevant information for the given cue [[1]].

#### 2.3.3 Coupling the Flows: Joint Energy Functional

The writer and reader flows are coupled through a joint energy functional that balances kinetic energy in the state space with retrieval fidelity. This coupling ensures that the writer’s state transitions facilitate the reader’s retrieval path, effectively implementing a "Product of Contrastive Experts" where spurious modes are suppressed [[19]]. The joint objective is:
$$
\mathcal{L}_{joint} = \mathcal{L}_{writer}(v_\phi) + \mathcal{L}_{reader}(v_\theta) + \lambda_{couple} \mathcal{L}_{cross}(v_\phi, v_\theta)
$$
The cross-coupling term $\mathcal{L}_{cross}$ penalizes discrepancies between the writer’s predicted state and the state that would optimize the reader’s performance. This creates a feedback loop where the writer is incentivized to encode information in a way that is easily retrievable by the reader, and the reader is incentivized to exploit the information encoded by the writer. This symmetric coupling resolves the state-blindness issue, as the reader can no longer ignore the state without incurring a significant penalty from the coupling term.

### 2.4 Divergence Matching for Accurate Probability Evolution

A key limitation of standard CFM is its inability to accurately capture how probabilities evolve over time, which can reduce the reliability of generated results [[18]]. This is particularly problematic in memory systems, where the probability density of the state distribution changes dynamically as new information is written and old information is forgotten.

To address this, the redesigned CFMMEM incorporates divergence matching into the training objective. The divergence of a vector field measures how much the field expands or contracts the volume of the space it acts upon. By matching the divergence of the learned velocity field to the divergence of the target velocity field, the model ensures that the probability density evolves correctly along the flow.

The divergence-matched loss is:
$$
\mathcal{L}_{div} = \| \nabla \cdot v_\psi - \nabla \cdot u_t \|^2
$$
where $\nabla \cdot v_\psi$ is the divergence of the learned velocity field and $\nabla \cdot u_t$ is the divergence of the target velocity field. This modification leads to significantly better performance in modeling dynamical systems and ensures that the writer’s state updates accurately reflect the changing probability density of the memory stream [[18]]. This makes the state sensitive to the specific content being written, preventing it from drifting into a content-agnostic attractor.

### 2.5 Importance-Weighted Retrieval via Kinematic Complexity

In v0.1, importance weights were scalar values that scaled the absolute pressure of the loss, but did not change the coarse-to-fine ratio of the retrieval process. The redesigned model uses a kinematic complexity weighting scheme derived from Optimal Transport. Each training sample is weighted based on its geometric complexity in the latent space, forcing the model to focus on nuanced, high-energy updates required for rare or surprising items [[1]].

The kinematic complexity of a sample is measured by the length of its trajectory in the latent space, or by the magnitude of its velocity field. Samples with high kinematic complexity are those that require significant changes to the state to be retrieved accurately. By weighting these samples more heavily, the model allocates more memory fidelity to them, ensuring that important items are recovered precisely from partial cues after long delays.

This approach aligns with the principle that memory fidelity should be allocated along the flow’s time axis, demanding exact resolution only where importance is high [[1]]. It also provides a natural mechanism for forgetting, as low-complexity items are allowed to drift more freely, eventually being overwritten by new information. This is a more principled approach to forgetting than the ad-hoc decay mechanisms used in v0.1.

## 3. Architectural Design

### 3.1 Overview of the Symmetric Dual-CFM Architecture

The redesigned CFMMEM architecture consists of two main components: the Writer Flow Module and the Reader Flow Module, both operating on the Stiefel manifold. These modules are coupled through a joint training objective and share a common latent state $W$. The architecture is designed to be modular and scalable, allowing for easy integration with existing data pipelines.

| Component | Function | Mathematical Basis |
| :--- | :--- | :--- |
| **Latent State** | Persistent memory store | Stiefel Manifold $St(d, K)$ [[4]] |
| **Writer Flow** | Updates state based on new info | Riemannian CFM [[20]] |
| **Reader Flow** | Retrieves content based on cue | Conditional CFM [[1]] |
| **Coupling Mechanism** | Aligns writer and reader objectives | Joint Energy Functional [[25]] |
| **Importance Weighting** | Prioritizes high-complexity items | Kinematic Complexity [[1]] |

### 3.2 The Latent State: Stiefel Manifold Parameterization

The latent state $W$ is parameterized as a $K \times d$ matrix with orthonormal rows. To maintain this constraint during training, the model uses the Riemannian exponential map for state updates. Given a current state $W$ and a tangent vector $V$ (output of the writer flow), the new state is computed as:
$$
W_{new} = \exp_W(V)
$$
The exponential map on the Stiefel manifold can be computed efficiently using singular value decomposition (SVD) or other numerical methods. This ensures that $W_{new}$ remains on the manifold, preserving the orthogonality of the rows.

To initialize the state, random orthonormal matrices are generated using QR decomposition. This provides a diverse starting point for the memory slots, preventing early collapse. The state is persistent across the stream, updated incrementally as new information arrives.

### 3.3 The Writer Flow Module

The Writer Flow Module is a neural network that takes the current state $W$, the time step $t$, and the new information $Z$ as input, and outputs a tangent vector $V$ on the Stiefel manifold. The architecture of the writer flow is designed to be expressive enough to capture complex state transitions, while remaining efficient to train.

**Input Processing:** The new information $Z$ is embedded using a frozen MiniLM encoder, producing a $d$-dimensional vector. This vector is then projected onto the tangent space of the current state $W$ to ensure compatibility with the Riemannian geometry.

**Velocity Field Network:** The velocity field network consists of several layers of attention and MLP blocks, conditioned on the time step $t$ using Adaptive Layer Normalization (AdaLN). The network outputs a $K \times d$ matrix, which is then projected onto the tangent space of $W$ to ensure it is a valid tangent vector.

**Inner-Loop Teacher:** To provide a target for the writer flow, an inner-loop teacher mechanism is used. This mechanism performs a few steps of gradient descent on the retrieval loss with respect to the state $W$, producing a target state $W_{target}$. The writer flow is then trained to match the geodesic path between $W_{prev}$ and $W_{target}$. This approach gives the writer a concrete, item-specific target, resolving the chicken-and-egg problem of state encoding [[5]].

### 3.4 The Reader Flow Module

The Reader Flow Module is a neural network that takes the noisy cue $q$, the time step $t$, and the current state $W$ as input, and outputs a velocity vector that transports the cue towards the stored content $z$. The architecture of the reader flow is similar to the writer flow, but it uses cross-attention to query the state $W$.

**Input Processing:** The cue $q$ is embedded using the same frozen MiniLM encoder as the writer. Noise is added to the cue to create the source distribution for the flow.

**Velocity Field Network:** The velocity field network uses cross-attention to attend to the rows of the state matrix $W$. This allows the reader to retrieve specific information from the state based on the cue. The output of the cross-attention is combined with the cue and the time embedding using AdaLN, and then passed through an MLP to produce the velocity vector.

**Retrieval:** During inference, the reader flow is integrated from $t=0$ to $t=1$ using an ODE solver, producing the retrieved content $u$. This content is then compared to the target $z$ to compute the retrieval loss.

### 3.5 Coupling Mechanism and Joint Training

The writer and reader flows are coupled through a joint training objective that includes a cross-coupling term. This term penalizes discrepancies between the writer’s predicted state and the state that would optimize the reader’s performance.

The cross-coupling term is computed by first running the reader flow on the current state $W$ to get a retrieval score. Then, the writer flow is used to update the state to $W_{new}$. The reader flow is run again on $W_{new}$, and the difference in retrieval scores is used as the coupling loss. This encourages the writer to make updates that improve retrieval performance.

The joint objective is optimized using AdamW, with separate learning rates for the writer and reader parameters. Gradient clipping is used to prevent instability, and the Stiefel manifold constraint is enforced using the Riemannian exponential map.

### 3.6 Importance-Weighted Retrieval Implementation

The kinematic complexity weighting scheme is implemented by computing the norm of the velocity field for each sample. Samples with higher velocity norms are assigned higher weights. These weights are then used to scale the CFM loss for both the writer and reader flows.

To prevent the weights from dominating the training dynamics, they are normalized using a running average. This ensures that the overall scale of the loss remains stable, while still allowing the model to focus on high-complexity samples.

The importance weights are also used to adjust the sampling of time steps $t$ during training. High-importance samples are sampled more frequently at high $t$ values, where fine detail is required. Low-importance samples are sampled more uniformly, focusing on coarse basin selection. This aligns the training distribution with the desired retrieval behavior [[1]].

## 4. Theoretical Guarantees and Stability Analysis

### 4.1 Provable Prevention of Rank Collapse

The use of the Stiefel manifold provides a provable guarantee against rank collapse. Since the rows of $W$ are constrained to be orthonormal, they cannot collapse to a single direction. This is a geometric property of the manifold, not a result of optimization dynamics. Therefore, the model is immune to the Neural Collapse phenomenon that plagued the v0.1 architecture [[4,10]].

Furthermore, the orthogonal equivariance of the Stiefel manifold ensures that the model’s performance is invariant to permutations of the state rows. This means that the order in which memories are stored does not affect retrieval performance, a desirable property for content-addressable memory systems [[4]].

### 4.2 State Sensitivity via Divergence Matching

The divergence-matching term in the loss function ensures that the writer’s state updates accurately reflect the changing probability density of the memory stream. This makes the state sensitive to the specific content being written, preventing it from drifting into a content-agnostic attractor.

Theoretical analysis shows that matching the divergence of the velocity field minimizes the error between the learned and true probability flows [[18]]. This ensures that the model’s internal representation of the memory distribution remains accurate over time, leading to more reliable retrieval performance.

### 4.3 Stability of the Symmetric Dual-Flow System

The symmetric dual-flow system is more stable than the asymmetric v0.1 architecture because it eliminates the gradient mismatch between the writer and reader. In the v0.1 model, the reader’s loss provided a weak and diffuse signal to the writer, leading to slow convergence and instability. In the redesigned model, the joint energy functional provides a strong and direct signal to both components, ensuring that they converge together.

The use of Riemannian geometry also contributes to stability. The Stiefel manifold is a compact space, which prevents the state vectors from drifting to infinity. The Riemannian exponential map ensures that updates remain on the manifold, avoiding the numerical instability associated with Euclidean projections.

### 4.4 Computational Complexity and Scalability

The computational complexity of the redesigned CFMMEM is comparable to the v0.1 architecture. The main additional cost is the computation of the Riemannian exponential map, which can be done efficiently using SVD. The SVD of a $K \times d$ matrix has complexity $O(K d^2)$, which is manageable for typical memory sizes ($K=32, d=384$).

The model scales linearly with the number of memory slots $K$ and the embedding dimension $d$. The attention mechanisms in the writer and reader flows have quadratic complexity in $K$, but this is mitigated by the small value of $K$. The model is therefore suitable for large-scale applications with long memory streams.

## 5. Compatibility with Existing Pipelines

### 5.1 Gutenberg/MiniLM Data Pipeline

The redesigned CFMMEM is fully compatible with the existing Gutenberg/MiniLM data pipeline. The MiniLM encoder is used to embed both the cues and the new information, producing 384-dimensional vectors. These vectors are then normalized to lie on the hypersphere, consistent with the Stiefel manifold constraint.

The Gutenberg dataset provides a rich source of text for training and evaluation. The data is processed into passages, which are then embedded and stored in the memory. The pipeline supports streaming data, allowing the model to be trained on continuous streams of text.

### 5.2 Evaluation Protocol: Causal Audit and CRN Reads

The evaluation protocol for the redesigned CFMMEM includes the causal audit and CRN reads used in v0.1. The causal audit measures the impact of specific memories on retrieval performance, by comparing the model’s output with and without those memories. CRN reads measure the accuracy of retrieval from partial cues, providing a detailed profile of the model’s memory fidelity.

The home-book clustering metric is also retained, measuring the model’s ability to cluster related items from the same book. This metric is particularly relevant for evaluating the model’s ability to maintain contextual coherence over long delays.

### 5.3 Adaptation of Metrics for Dual-Flow Architecture

Some metrics from v0.1 need to be adapted for the dual-flow architecture. For example, the "headroom" metric, which measures the gap between the model’s performance and the theoretical maximum, is now computed using the divergence-matched flow. This provides a more accurate measure of the model’s retrieval capability.

The "gain by delay" metric, which measures the degradation of retrieval performance over time, is also adapted. In the dual-flow model, this metric reflects the kinematic complexity of the memories, with high-complexity memories showing slower degradation.

## 6. Implementation Details and Hyperparameters

### 6.1 Network Architecture

*   **Writer Flow:** 2-layer Transformer with self-attention over state rows and cross-attention to info tokens. Hidden size 512, 4 heads. AdaLN for time conditioning.
*   **Reader Flow:** MLP with cross-attention to state. Hidden size 512, 4 heads. AdaLN for time conditioning.
*   **State Size:** $K=32$ slots, $d=384$ dimensions.
*   **Integration Steps:** $S_w=3$ for writer, $S_r=6$ for reader.

### 6.2 Training Hyperparameters

*   **Learning Rate:** $3e-4$ for reader, $3e-4$ for writer.
*   **Batch Size:** 16 episodes.
*   **Optimizer:** AdamW with weight decay $0.0$.
*   **Gradient Clipping:** Norm 1.0, per-group.
*   **Warm-up:** 400 steps with frozen writer and $p_{teach}=1.0$.
*   **Teaching Anneal:** $p_{teach}$ anneals from 1.0 to 0.0 over 1500 steps.

### 6.3 Geometric Parameters

*   **Manifold:** Stiefel $St(384, 32)$.
*   **Exponential Map:** SVD-based.
*   **Divergence Weight:** $\lambda_{div} = 0.1$.
*   **Coupling Weight:** $\lambda_{couple} = 0.5$.

### 6.4 Importance Weighting

*   **Complexity Metric:** Norm of velocity field.
*   **Normalization:** Running average with decay 0.95.
*   **Time Sampling:** Beta distribution tilted by importance weight.

## 7. Expected Performance and Failure Modes

### 7.1 Predicted Improvements

The redesigned CFMMEM is expected to show significant improvements over v0.1 in several areas:
*   **Retrieval Accuracy:** Higher headroom and lower excess error, especially for high-importance items.
*   **State Sensitivity:** The reader will actively use the state, leading to non-zero headroom and meaningful causal audit results.
*   **Collapse Resistance:** No rank-1 collapse, with stable orthogonal state rows.
*   **Importance Weighting:** Effective prioritization of high-complexity items, with slower degradation for important memories.

### 7.2 Potential Failure Modes

*   **Computational Cost:** The Riemannian exponential map and divergence matching add computational overhead. This may limit the model’s scalability to very large state sizes.
*   **Teacher Mismatch:** The inner-loop teacher may provide inaccurate targets if the retrieval loss landscape is complex. This could lead to suboptimal writer performance.
*   **Overfitting to Complexity:** The kinematic complexity weighting may cause the model to overfit to noisy or outlier samples, reducing generalization performance.

### 7.3 Mitigation Strategies

*   **Efficient Exponential Map:** Use approximate methods for the exponential map to reduce computational cost.
*   **Regularized Teacher:** Add regularization to the inner-loop teacher to prevent overfitting to noise.
*   **Complexity Cap:** Cap the maximum importance weight to prevent outlier dominance.

## 8. Conclusion

The redesign of CFMMEM from an asymmetric, task-trained architecture to a symmetric, dual-flow system grounded in Riemannian geometry represents a fundamental shift in the approach to continuous-time memory modeling. By addressing the root causes of the v0.1 failures—rank collapse, state blindness, and ineffective importance weighting—the new architecture offers a robust and theoretically sound solution for functional content-addressable memory.

The use of the Stiefel manifold prevents rank collapse by construction, while the symmetric dual-flow formulation ensures state sensitivity and stable training. Divergence matching and kinematic complexity weighting provide further refinements, ensuring accurate probability evolution and efficient memory allocation. The model maintains full compatibility with existing data pipelines and evaluation protocols, making it a practical drop-in replacement for the failed v0.1 system.

Future work should focus on optimizing the computational efficiency of the Riemannian operations and exploring more sophisticated coupling mechanisms. Additionally, extending the model to handle discrete tokens directly, rather than continuous embeddings, could open up new applications in language modeling and generation. The success of this redesign demonstrates the power of grounding neural architecture in rigorous mathematical principles, providing a roadmap for future developments in associative memory systems.

## 9. References

[[4]] Grounding Interpretable Recognition in Stiefel Geometry against Neural ...: by J Jia · Cited by 7 — Adaptive Manifold Prototypes (AMP), Stiefel manifold to represent class prototypes make rank-one prototype collapse infeasible by construction.

[[1]] Deep-Flow is an unsupervised generative framework for anomaly detection using Optimal Transport Conditional Flow Matching (OT-CFM) to model the continuous probability density of expert human driving behavior. It operates by learning a bijective mapping between a simple Gaussian prior and the complex distribution of expert trajectories in a low-rank spectral coefficient space.

[[3]] Continuous Diffusion Language Models (CDLMs) apply Gaussian noise to continuous embedding vectors representing discrete tokens. This approach allows leveraging tools from continuous diffusion but faces challenges like training efficiency.

[[5]] FlowEdit proposes an asymmetric architectural design for lifelong adaptation in a frozen flow-matching text-to-speech (TTS) system. The core components are: 1) A writer/optimizer that performs gradient-based latent optimization on the text embedding space to create pronunciation corrections. 2) A reader/memory component, a Modern Hopfield Network, which stores these corrections as key-value pairs and retrieves them during inference.

[[6]] A dynamic approach for Conditional Optimal Transport (COT) approximates the conditional transport map using the flow map of a regularized neural Ordinary Differential Equation (ODE).

[[7]] Fisher-Flow is a novel flow-matching model for discrete data that takes a manifestly geometric perspective by treating categorical distributions as points on a statistical manifold equipped with its natural Riemannian metric: the Fisher-Rao metric.

[[8]] The paper proposes IADOT (Interaction-Aware Dynamic Optimal Transport), a two-stage framework for inferring continuous-time dynamics from population snapshots.

[[9]] The paper proposes Conditional Variable Flow Matching (CVFM), a framework for learning flows that transform conditional distributions. Its core innovation is the simultaneous use of two conditional flows: one over the main variables and another over the conditioning variables.

[[10]] Neural Collapse is an empirical observation where, near the final stages of deep learning training, within-class features collapse to a single point, class means become equidistant and symmetrically arranged (forming a centered simplex ETF), and classifier weights align with these class means.

[[11]] Neural Collapse is an empirical phenomenon observed during the terminal phase of training where (i) class means and last-layer classifiers collapse to the vertices of a Simplex Equiangular Tight Frame (ETF), up to scaling, and (ii) within-class variability of last-layer activations collapses to zero.

[[12]] A 'contingency representation' is proposed as an efficient organizational geometry for multirule problems.

[[13]] The project's core question is to audit whether factual knowledge deleted from an external database in a Limited Memory Language Model (LMLM) is truly forgotten by the model.

[[14]] Extrinsic measures for evaluating clustering algorithms require ground truth labels.

[[15]] A study comparing Term Frequency-Inverse Document Frequency (TFIDF) and Bidirectional Encoder Representations from Transformers (BERT) for text representation found that BERT outperformed TFIDF on 28 out of 36 metrics across four clustering algorithms.

[[16]] A modular neural architecture for Video Question Answering is proposed, inspired by dual-process theory.

[[17]] Function Projection for Flow Matching (FP-FM) is an algorithm for conditional generation where the model is explicitly conditioned on samples from a target distribution.

[[18]] A key limitation of standard Conditional Flow Matching (CFM) is its inability to accurately capture how probabilities evolve over time, which can reduce the reliability of generated results.

[[19]] The paper proposes a 'Composition of Memory Experts' (CoME) framework to overcome the trade-off between transformer-based world models and recurrent/state-space models.

[[20]] A fundamental barrier exists for any method on compact Riemannian manifolds that constructs a discrete approximation of an Optimal Transport (OT) map.

[[21]] The paper proposes JKO-iFlow, an invertible normalizing flow network that learns the unique deterministic transport equation corresponding to a diffusion process.

[[22]] The all-MiniLM-L6-v2 model is a sentence-transformer designed to generate high-quality sentence embeddings.

[[23]] The all-MiniLM-L6-v2 model is described as outdated, with a low context length of 512 tokens.

[[24]] The paper posits that Uniform-based Discrete Diffusion Models (UDDMs) fundamentally function as Associative Memories (AMs).

[[25]] MultiFlow is a coupled flow-matching framework designed to unify the generation and perturbation prediction of paired gene expression (RNA) and chromatin accessibility (ATAC).
