
# LoRA: Low-Rank Adaptation of Large Language Models

### A Mathematical and Theoretical Study Guide

- **Subject:** Deep Learning · Large Language Models · Parameter-Efficient Fine-Tuning
- **Level:** Intermediate to Advanced
- **Focus:** Linear Algebra, Matrix Factorization, Gradient Descent, Optimization, and Transformer Architecture

---

## Table of Contents

<!-- 1. [Introduction to LoRA](#1-introduction-to-lora)
2. [The Problem: Full Fine-Tuning](#2-the-problem-full-fine-tuning)
3. [Mathematical Foundations: Matrix Rank](#3-mathematical-foundations-matrix-rank)
4. [Low-Rank Matrix Factorization](#4-low-rank-matrix-factorization)
5. [LoRA Architecture and Forward Pass](#5-lora-architecture-and-forward-pass)
6. [Numerical Example: Computing a LoRA Update](#6-numerical-example-computing-a-lora-update)
7. [Theoretical Foundations of LoRA](#7-theoretical-foundations-of-lora)
   - [7.1 Intrinsic Dimensionality](#71-intrinsic-dimensionality)
   - [7.2 Low-Rank Task-Specific Updates](#72-low-rank-task-specific-updates)
   - [7.3 Singular Value Decomposition (SVD)](#73-singular-value-decomposition-svd)
8. [How LoRA Learns: Gradient Descent](#8-how-lora-learns-gradient-descent)
9. [LoRA Initialization](#9-lora-initialization)
10. [Parameter and Memory Efficiency](#10-parameter-and-memory-efficiency)
11. [LoRA Inside Transformer Architecture](#11-lora-inside-transformer-architecture)
12. [Inference and Weight Merging](#12-inference-and-weight-merging)
13. [Understanding the Rank Hyperparameter](#13-understanding-the-rank-hyperparameter)
14. [LoRA vs. QLoRA](#14-lora-vs-qlora)
15. [Limitations and Theoretical Considerations](#15-limitations-and-theoretical-considerations)
16. [Complete Mathematical Workflow](#16-complete-mathematical-workflow)
17. [Worked Mathematical Exercises](#17-worked-mathematical-exercises)
18. [Glossary](#18-glossary)
19. [References](#19-references) -->

| **Part** | **Sections** |
|:-----|:---------|
| **Foundations** | [1. Introduction to LoRA](#1-introduction-to-lora)<br>[2. The Problem: Full Fine-Tuning](#2-the-problem-full-fine-tuning)<br>[3. Mathematical Foundations: Matrix Rank](#3-mathematical-foundations-matrix-rank)<br>[4. Low-Rank Matrix Factorization](#4-low-rank-matrix-factorization) |
| **Architecture and Example** | [5. LoRA Architecture and Forward Pass](#5-lora-architecture-and-forward-pass)<br>[6. Numerical Example: Computing a LoRA Update](#6-numerical-example-computing-a-lora-update) |
| **Theory** | [7. Theoretical Foundations of LoRA](#7-theoretical-foundations-of-lora)<br>&nbsp;&nbsp;&nbsp;&nbsp;[7.1 Intrinsic Dimensionality](#71-intrinsic-dimensionality)<br>&nbsp;&nbsp;&nbsp;&nbsp;[7.2 Low-Rank Task-Specific Updates](#72-low-rank-task-specific-updates)<br>&nbsp;&nbsp;&nbsp;&nbsp;[7.3 Singular Value Decomposition (SVD)](#73-singular-value-decomposition-svd) |
| **Optimization and Efficiency** | [8. How LoRA Learns: Gradient Descent](#8-how-lora-learns-gradient-descent)<br>[9. LoRA Initialization](#9-lora-initialization)<br>[10. Parameter and Memory Efficiency](#10-parameter-and-memory-efficiency) |
| **In Practice** | [11. LoRA Inside Transformer Architecture](#11-lora-inside-transformer-architecture)<br>[12. Inference and Weight Merging](#12-inference-and-weight-merging)<br>[13. Understanding the Rank Hyperparameter](#13-understanding-the-rank-hyperparameter)<br>[14. LoRA vs. QLoRA](#14-lora-vs-qlora) |
| **Limits** | [15. Limitations and Theoretical Considerations](#15-limitations-and-theoretical-considerations) |
| **Review and Reference** | [16. Complete Mathematical Workflow](#16-complete-mathematical-workflow)<br>[17. Worked Mathematical Exercises](#17-worked-mathematical-exercises)<br>[18. Glossary](#18-glossary)<br>[19. References](#19-references) |


---

## 1. Introduction to LoRA

**LoRA** stands for **Low-Rank Adaptation**.

It is a **parameter-efficient fine-tuning (PEFT)** technique that allows us to adapt pretrained neural networks without updating all their original parameters. It is widely used to fine-tune Large Language Models (LLMs), including Llama, Mistral, and Qwen.

### 1.1 The central idea

A pretrained neural network already contains valuable knowledge learned during pretraining. When adapting it to a new task, we traditionally modify its original weight matrices.

LoRA takes a different approach: instead of directly modifying a large weight matrix, it learns a **small, low-rank update**.

The fundamental equation is:

$$
W = W_0 + \Delta W
$$

where:

- $W_0$: original pretrained weight matrix
- $\Delta W$: task-specific weight update
- $W$: effective adapted weight matrix

LoRA approximates the update using two smaller matrices:

$$
\Delta W = BA
$$

Consequently:

$$
W = W_0 + BA
$$

In practice, a scaling factor is introduced:

$$
W = W_0 + \frac{\alpha}{r}BA
$$

This is the fundamental mathematical principle behind LoRA.

### 1.2 Why is this useful?

Consider adapting an LLM to:

- Medical question answering
- Financial analysis
- Legal document understanding
- Python code generation
- Domain-specific classification
- A particular writing style

Instead of training every parameter of the original model, LoRA trains a relatively small number of additional parameters. The pretrained model remains **frozen**.

> **Key takeaway:** LoRA reduces the number of trainable parameters by restricting the space in which task-specific updates can be learned.

---

## 2. The Problem: Full Fine-Tuning

To understand LoRA, we first need to understand conventional fine-tuning.

### 2.1 A neural network layer

Consider a linear transformation:

$$
y = Wx
$$

where:

- $x \in \mathbb{R}^{d_{in}}$ is the input vector
- $W \in \mathbb{R}^{d_{out} \times d_{in}}$ is the weight matrix
- $y \in \mathbb{R}^{d_{out}}$ is the output vector

Suppose a pretrained model has the following weight matrix:

$$
W_0 \in \mathbb{R}^{4096 \times 4096}
$$

Its parameter count is:

$$
4096 \times 4096 = 16{,}777{,}216
$$

That means this single matrix contains approximately **16.78 million parameters**.

### 2.2 Full fine-tuning

During traditional fine-tuning, the weight matrix is updated:

$$
W = W_0 + \Delta W
$$

The update matrix has the same dimensions as the original matrix:

$$
\Delta W \in \mathbb{R}^{4096 \times 4096}
$$

Therefore, all 16,777,216 entries potentially need to be trained.

Large language models contain many such matrices. This creates several challenges:

- High GPU memory consumption
- Large optimizer states
- Expensive gradient computation
- Expensive storage of separate fine-tuned model versions

LoRA addresses these problems by introducing a **constrained update**.

---

## 3. Mathematical Foundations: Matrix Rank

The first important mathematical concept behind LoRA is **matrix rank**.

### 3.1 What is matrix rank?

The rank of a matrix is the **maximum number of linearly independent rows** (which always equals the maximum number of linearly independent columns).

Consider:

$$
A =
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

Observe:

$$
R_2 = 2R_1, \qquad R_3 = 3R_1
$$

All rows are linearly dependent on the first row. Only one row is linearly independent. Therefore:

$$
\operatorname{rank}(A) = 1
$$

Although the matrix contains nine elements, its effective dimensionality is one.

### 3.2 Why does rank matter?

A matrix can contain many numerical entries without containing an equally large number of independent directions.

This is important because task-specific neural network updates may be representable, or approximately representable, using fewer independent directions. LoRA exploits this idea: instead of learning an unrestricted update matrix, it restricts the update to have a **low rank**.

---

## 4. Low-Rank Matrix Factorization

The central mathematical operation in LoRA is **low-rank matrix factorization**.

### 4.1 Matrix decomposition

Suppose we have a matrix:

$$
\Delta W \in \mathbb{R}^{d_{out} \times d_{in}}
$$

LoRA represents it as:

$$
\Delta W = BA
$$

where:

$$
A \in \mathbb{R}^{r \times d_{in}}, \qquad B \in \mathbb{R}^{d_{out} \times r}
$$

and:

$$
r \ll \min(d_{in}, d_{out})
$$

Here, $r$ is the **rank (bottleneck dimension)** of the adaptation. More precisely, $r$ is an upper bound: $\operatorname{rank}(BA) \le r$.

### 4.2 Parameter reduction

For full fine-tuning, the number of trainable parameters is:

$$
P_{\text{full}} = d_{out} \, d_{in}
$$

For LoRA:

$$
P_{\text{LoRA}} = r \, d_{in} + d_{out} \, r
$$

Factoring out $r$:

$$
P_{\text{LoRA}} = r \, (d_{in} + d_{out})
$$

When both dimensions equal $d$:

$$
P_{\text{full}} = d^2, \qquad P_{\text{LoRA}} = 2rd
$$

The parameter reduction ratio is:

$$
\frac{P_{\text{full}}}{P_{\text{LoRA}}} = \frac{d^2}{2rd}
$$

Therefore:

$$
\text{Reduction ratio} = \frac{d}{2r}
$$

For sufficiently large $d$ and small $r$, the savings are substantial.

---

## 5. LoRA Architecture and Forward Pass

The original pretrained matrix remains **frozen**. Two trainable matrices are introduced alongside it.

### 5.1 The forward-pass equation

The standard LoRA forward pass is:

$$
y = W_0 x + \frac{\alpha}{r} BAx
$$

where:

| Symbol | Description |
|:------:|:------------|
| $W_0$ | Frozen pretrained weights |
| $A$ | First trainable low-rank matrix |
| $B$ | Second trainable low-rank matrix |
| $r$ | LoRA rank |
| $\alpha$ | Scaling hyperparameter |
| $x$ | Input vector |
| $y$ | Output vector |

Define the scaling factor:

$$
s = \frac{\alpha}{r}
$$

Then:

$$
y = W_0 x + s\,BAx
$$

### 5.2 Understanding the two matrices

The LoRA path can be understood as two transformations.

First, the input is projected into a lower-dimensional space:

$$
z = Ax, \qquad z \in \mathbb{R}^{r}
$$

Then it is projected back into the output space:

$$
\Delta y = Bz = BAx
$$

With scaling:

$$
\Delta y = s\,BAx
$$

Finally, the update is added to the original model output:

$$
y = W_0 x + s\,BAx
$$

**Intuition:**

- $A$ **compresses** the input representation.
- $B$ **reconstructs** a task-specific contribution in the original output space.

The two matrices form a low-dimensional adaptation pathway.

---

## 6. Numerical Example: Computing a LoRA Update

Let's work through a complete example. Suppose the pretrained matrix is:

$$
W_0 =
\begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6 \\
7 & 8 & 9
\end{bmatrix}
$$

Choose:

$$
A = \begin{bmatrix} 1 & 0 & -1 \end{bmatrix},
\qquad
B = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}
$$

The rank is $r = 1$. Assume $\alpha = 2$. Therefore:

$$
s = \frac{\alpha}{r} = 2
$$

### 6.1 Calculate the low-rank update

$$
BA =
\begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}
\begin{bmatrix} 1 & 0 & -1 \end{bmatrix}
=
\begin{bmatrix}
1 & 0 & -1 \\
2 & 0 & -2 \\
3 & 0 & -3
\end{bmatrix}
$$

### 6.2 Apply the scaling factor

$$
s\,BA = 2
\begin{bmatrix}
1 & 0 & -1 \\
2 & 0 & -2 \\
3 & 0 & -3
\end{bmatrix}
=
\begin{bmatrix}
2 & 0 & -2 \\
4 & 0 & -4 \\
6 & 0 & -6
\end{bmatrix}
$$

### 6.3 Calculate the effective weight matrix

$$
W_{\text{effective}} = W_0 + s\,BA
$$

Substituting:

$$
W_{\text{effective}} =
\begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6 \\
7 & 8 & 9
\end{bmatrix}
+
\begin{bmatrix}
2 & 0 & -2 \\
4 & 0 & -4 \\
6 & 0 & -6
\end{bmatrix}
=
\begin{bmatrix}
3 & 2 & 1 \\
8 & 5 & 2 \\
13 & 8 & 3
\end{bmatrix}
$$

### 6.4 What have we achieved?

The original matrix contains $3 \times 3 = 9$ parameters.

LoRA introduces only $3 + 3 = 6$ trainable parameters.

We have created a rank-1 modification using only six trainable values. For real LLM weight matrices, the reduction can be dramatically larger.

---

## 7. Theoretical Foundations of LoRA

Several theoretical ideas help explain why low-rank adaptation can be effective.

### 7.1 Intrinsic Dimensionality

#### The basic idea

A neural network might contain millions or billions of parameters. However, adapting it to a particular task might not require changing every parameter independently.

Imagine a model parameter vector:

$$
\theta \in \mathbb{R}^{10{,}000{,}000}
$$

Conventional fine-tuning can modify all ten million dimensions. But suppose a useful task-specific adaptation can be found in a subspace of dimension 100. We can represent the update as:

$$
\Delta\theta = Uz
$$

where:

$$
U \in \mathbb{R}^{10{,}000{,}000 \times 100}, \qquad z \in \mathbb{R}^{100}
$$

The task-specific update is controlled by only 100 coordinates. This is an example of the **intrinsic dimensionality** perspective.

#### Connection to LoRA

LoRA uses a similar restriction on matrix updates:

$$
\Delta W = BA
$$

Instead of learning an unrestricted matrix, it learns within a restricted family of low-rank matrices.

> **Important distinction:** Intrinsic dimensionality is a broader hypothesis about neural network optimization. LoRA does not prove that every adaptation task requires only a small rank.

### 7.2 Low-Rank Task-Specific Updates

The original LoRA research is motivated by the hypothesis that weight updates from full fine-tuning can exhibit **low effective rank**.

Consider:

$$
\Delta W =
\begin{bmatrix}
2 & 4 & 6 \\
1 & 2 & 3 \\
3 & 6 & 9
\end{bmatrix}
$$

Notice that:

$$
R_2 = \tfrac{1}{2}R_1, \qquad R_3 = \tfrac{3}{2}R_1
$$

Therefore:

$$
\operatorname{rank}(\Delta W) = 1
$$

Although the matrix contains nine entries, it can be represented as $\Delta W = BA$ with:

$$
B = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix},
\qquad
A = \begin{bmatrix} 1 & 2 & 3 \end{bmatrix}
$$

Multiplying:

$$
BA =
\begin{bmatrix}
2 & 4 & 6 \\
1 & 2 & 3 \\
3 & 6 & 9
\end{bmatrix}
$$

This reproduces the entire update **exactly**.

The implication is that if a task-specific update is low-rank, it can be represented with fewer trainable parameters. The original LoRA paper experimentally studies this phenomenon.

### 7.3 Singular Value Decomposition (SVD)

SVD provides another mathematical explanation for low-rank approximations. Any real matrix $M$ can be decomposed as:

$$
M = U \Sigma V^{T}
$$

where:

- $U$ contains the left singular vectors
- $V$ contains the right singular vectors
- $\Sigma$ contains the singular values

The singular values describe the magnitude associated with different directions.

#### Example

Suppose:

$$
\Sigma =
\begin{bmatrix}
10 & 0 & 0 \\
0 & 2 & 0 \\
0 & 0 & 0.1
\end{bmatrix}
$$

The three singular values are:

$$
\sigma_1 = 10, \qquad \sigma_2 = 2, \qquad \sigma_3 = 0.1
$$

The first direction contributes the most; the third contributes relatively little. A rank-2 approximation discards the third singular direction:

$$
\Sigma_2 =
\begin{bmatrix}
10 & 0 & 0 \\
0 & 2 & 0 \\
0 & 0 & 0
\end{bmatrix}
$$

The corresponding approximation is:

$$
M_2 = U \Sigma_2 V^{T}
$$

According to the **Eckart–Young theorem**, this is the best rank-2 approximation in the Frobenius norm. The approximation error is:

$$
\lVert M - M_2 \rVert_F = 0.1
$$

More generally, if the singular values are ordered from largest to smallest:

$$
\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_n
$$

the best rank-$r$ approximation has error:

$$
\lVert M - M_r \rVert_F = \sqrt{\sum_{i=r+1}^{n} \sigma_i^2}
$$

#### Connection to LoRA

Low-rank approximation suggests that a matrix can sometimes be represented effectively using only its most important directions.

However, standard LoRA does **not** calculate an SVD of the ideal full fine-tuning update. Instead, it learns the matrices $A$ and $B$ directly using gradient-based optimization.

---

## 8. How LoRA Learns: Gradient Descent

Now we examine the optimization process. The pretrained weights are frozen; only $A$ and $B$ are updated.

### 8.1 Forward pass

Start with:

$$
y = W_0 x + s\,BAx, \qquad s = \frac{\alpha}{r}
$$

Suppose the model is trained using a loss function:

$$
\mathcal{L} = \mathcal{L}(y, y_{\text{target}})
$$

The objective is to minimize:

$$
\min_{A,B} \; \mathcal{L}(y, y_{\text{target}})
$$

The original matrix $W_0$ remains fixed.

### 8.2 Gradient with respect to $B$

Define:

$$
g = \frac{\partial \mathcal{L}}{\partial y}
$$

Using the chain rule:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\partial \mathcal{L}}{\partial y} \frac{\partial y}{\partial B}
$$

Recall $y = W_0 x + s\,BAx$. The derivative with respect to $B$ is:

$$
\frac{\partial \mathcal{L}}{\partial B} = s \, g \, (Ax)^{T}
$$

This gradient tells us how to change $B$ to reduce the loss.

### 8.3 Gradient with respect to $A$

Similarly:

$$
\frac{\partial \mathcal{L}}{\partial A} = \frac{\partial \mathcal{L}}{\partial y} \frac{\partial y}{\partial A}
$$

Therefore:

$$
\frac{\partial \mathcal{L}}{\partial A} = s \, B^{T} g \, x^{T}
$$

These are the two central LoRA gradient equations. Notice that we do not calculate a weight gradient for $W_0$. This is one of the reasons LoRA reduces training memory requirements.

### 8.4 Updating the matrices

Using gradient descent:

$$
A_{t+1} = A_t - \eta \frac{\partial \mathcal{L}}{\partial A}
$$

$$
B_{t+1} = B_t - \eta \frac{\partial \mathcal{L}}{\partial B}
$$

where:

- $\eta$ is the learning rate
- $t$ is the training step

In practice, **Adam** or **AdamW** is commonly used instead of basic gradient descent. The Adam update is based on exponentially weighted first and second gradient moments. For gradient $g_t$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2
$$

After bias correction:

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

The parameter update is:

$$
\theta_{t+1} = \theta_t - \eta \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

In LoRA, this optimization is applied to the trainable adapter parameters.

---

## 9. LoRA Initialization

The original LoRA implementation typically initializes:

- $A$ using random Gaussian values
- $B$ with zeros

Mathematically:

$$
A \sim \mathcal{N}(0, \sigma^2), \qquad B = 0
$$

> **Note:** Some libraries use a different random scheme for $A$ (for example, Hugging Face PEFT uses Kaiming-uniform initialization by default). The essential point is the same: $A$ is random and $B$ is zero.

### 9.1 Why initialize $B$ to zero?

Initially:

$$
BA = 0
$$

Therefore $y = W_0 x + s\,BAx$ simplifies to:

$$
y = W_0 x
$$

The model initially behaves **exactly like the pretrained model**. This avoids introducing an arbitrary adaptation at the beginning of training.

### 9.2 A subtle gradient property

Recall:

$$
\frac{\partial \mathcal{L}}{\partial A} = s \, B^{T} g \, x^{T}
$$

Since initially $B = 0$, we get:

$$
\frac{\partial \mathcal{L}}{\partial A} = 0
$$

However:

$$
\frac{\partial \mathcal{L}}{\partial B} = s \, g \, (Ax)^{T}
$$

can be nonzero. Therefore, $B$ initially receives a gradient while $A$ does not. Once $B$ becomes nonzero, $A$ can also receive gradients. This is an important property of the standard initialization strategy.

---

## 10. Parameter and Memory Efficiency

Let's quantify the savings. Consider a weight matrix:

$$
W_0 \in \mathbb{R}^{4096 \times 4096}
$$

### 10.1 Full fine-tuning

$$
P_{\text{full}} = 4096^2 = 16{,}777{,}216
$$

### 10.2 LoRA with rank 8

Choose $r = 8$. The first matrix contains:

$$
P_A = 8 \times 4096 = 32{,}768
$$

The second matrix contains:

$$
P_B = 4096 \times 8 = 32{,}768
$$

Total:

$$
P_{\text{LoRA}} = 32{,}768 + 32{,}768 = 65{,}536
$$

### 10.3 Parameter reduction

The reduction ratio is:

$$
\frac{16{,}777{,}216}{65{,}536} = 256
$$

Therefore, LoRA uses **256 times fewer trainable parameters** for this matrix.

Percentage reduction:

$$
\left(1 - \frac{65{,}536}{16{,}777{,}216}\right) \times 100 = 99.609375\%
$$

This comparison applies to **one matrix**.

### 10.4 GPU memory considerations

There are three major memory categories:

1. **Model weights.** The pretrained model weights still need to be loaded into GPU memory or otherwise made available for computation.
2. **Gradients.** Gradients are calculated for $A$ and $B$, not for the frozen original weights.
3. **Optimizer states.** Adam maintains additional moment estimates for trainable parameters. Because LoRA trains fewer parameters, its optimizer-state requirements are considerably smaller.

> **Important limitation:** LoRA does not eliminate activation memory. During backpropagation, activations must still be retained or recomputed as required to calculate gradients through the frozen network. Therefore, LoRA reduces memory requirements substantially, but does not eliminate the cost of training large models.

---

## 11. LoRA Inside Transformer Architecture

To understand practical LoRA implementations, we need to look at the Transformer architecture.

### 11.1 Self-attention

The attention mechanism uses three projections:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

where:

- $Q$: Query
- $K$: Key
- $V$: Value
- $X$: input token representations
- $W_Q, W_K, W_V$: projection matrices

Attention is calculated as:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{T}}{\sqrt{d_k}}\right)V
$$

### 11.2 Applying LoRA to attention projections

LoRA can modify the query projection:

$$
W_Q' = W_Q + \frac{\alpha}{r} B_Q A_Q
$$

It can also modify the value projection:

$$
W_V' = W_V + \frac{\alpha}{r} B_V A_V
$$

The key projection may remain unchanged:

$$
W_K' = W_K
$$

This is a common LoRA configuration.

> **Note on notation:** Here $Q = XW_Q$ uses the *row-vector* convention (tokens are rows of $X$), whereas the rest of this guide uses the *column-vector* convention $y = Wx$. The two differ only by transposition. The idea is identical: the frozen projection is augmented by a low-rank update $\frac{\alpha}{r}BA$ of the same shape.

### 11.3 Why adapt Query and Value?

- The **query** projection determines what information a token searches for.
- The **key** projection determines how tokens are matched.
- The **value** projection determines what information is passed forward.

Adapting Query and Value gives the model flexibility to change its attention behavior and the information it retrieves. However, adapting only Query and Value is not mandatory. Depending on the task and architecture, LoRA can also be applied to:

- Key projections
- Attention output projections
- Feed-forward network layers
- Other linear transformations

### 11.4 Practical example: Financial analysis

Imagine a pretrained LLM that already understands general English. We want it to become specialized in financial analysis. The training dataset contains:

- EBITDA explanations
- Balance sheet analysis
- Cash flow interpretation
- Financial risk identification
- Financial statement comparisons

LoRA learns task-specific transformations in selected projection matrices. The original model retains its general language capabilities while the adapter learns useful domain-specific behavior.

---

## 12. Inference and Weight Merging

One of LoRA's attractive properties is that its update can be **merged** into the original weight matrix. Recall:

$$
W' = W_0 + \frac{\alpha}{r} BA
$$

During inference, calculate:

$$
W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA
$$

Then the forward pass becomes:

$$
y = W_{\text{merged}}\, x
$$

This is mathematically equivalent to:

$$
y = W_0 x + \frac{\alpha}{r} BAx
$$

Therefore, after merging, the original LoRA method does not need a separate adapter computation at inference time.

### 12.1 Why is this important?

Merging offers:

- Efficient inference
- No additional sequential adapter layer
- Convenient deployment
- Compatibility with ordinary linear-layer execution

Numerical precision and model compatibility should be considered when merging and unmerging adapters.

---

## 13. Understanding the Rank Hyperparameter

The rank $r$ controls the **maximum rank** of the adaptation. Recall $\Delta W = BA$. Therefore:

$$
\operatorname{rank}(\Delta W) \le r
$$

### 13.1 Parameter comparison

For a $4096 \times 4096$ matrix:

| Rank $r$ | Trainable parameters | Reduction ratio |
|:--------:|---------------------:|:---------------:|
| 4   | 32,768    | 512× |
| 8   | 65,536    | 256× |
| 16  | 131,072   | 128× |
| 32  | 262,144   | 64×  |
| 64  | 524,288   | 32×  |
| 128 | 1,048,576 | 16×  |

### 13.2 What happens when rank increases?

Increasing rank provides a larger space of possible updates.

**Advantages:**

- Greater adaptation capacity
- Ability to represent more complex updates
- Potentially better performance on complex tasks

**Disadvantages:**

- More trainable parameters
- More optimizer memory
- More computation
- Potentially greater overfitting

A larger rank does not automatically improve generalization. The appropriate rank depends on the model, dataset, task, and training configuration.

---

## 14. LoRA vs. QLoRA

**QLoRA** combines low-rank adaptation with **quantization**. The two techniques solve related but different problems.

| Feature | LoRA | QLoRA |
|:--------|:-----|:------|
| Base model | Usually floating-point | Quantized, typically 4-bit |
| Base weights trainable? | No | No |
| Adapter trainable? | Yes | Yes |
| Main objective | Reduce trainable parameters | Further reduce GPU memory |
| Quantization required? | No | Yes |

### 14.1 Understanding quantization

Quantization represents numerical values using fewer bits. For example:

- **FP32:** 32 bits per value
- **FP16:** 16 bits per value
- **INT8:** 8 bits per value
- **4-bit quantization:** 4 bits per value

A simplified representation is:

$$
W_q = Q(W)
$$

where:

- $W$ is the original weight
- $Q$ is the quantization operation
- $W_q$ is the quantized representation

In QLoRA, the frozen base model is stored in a quantized format, while trainable LoRA adapters are used for adaptation. The forward pass can be conceptually expressed as:

$$
y = D(W_q)\,x + \frac{\alpha}{r} BAx
$$

where $D(W_q)$ represents the dequantized weights as used in computation.

QLoRA also uses techniques such as **NF4 quantization**, **double quantization**, and **paged optimizers**.

> **Note:** In QLoRA the adapter matrices $A$ and $B$ are kept in higher precision (e.g., BF16), while the base weights are stored in 4-bit. Merging an adapter into a 4-bit base model is therefore not exact, since the merged weights must be re-quantized or the base dequantized first.

**Key distinction:**

- LoRA reduces **trainable parameters**.
- QLoRA additionally reduces the **memory required to store the pretrained model**.

---

## 15. Limitations and Theoretical Considerations

LoRA is powerful, but it has limitations.

### 15.1 Low-rank capacity limitations

Suppose an ideal full fine-tuning update has rank 100:

$$
\operatorname{rank}(\Delta W) = 100
$$

But we choose $r = 4$. The LoRA adapter cannot represent that update exactly; it must find an approximation.

### 15.2 Rank does not equal intelligence

Increasing rank expands the available adaptation space. However, it does not guarantee better performance. The quality of the dataset, optimization, and pretrained model also matters.

### 15.3 Dependence on pretrained knowledge

LoRA adapts an existing model. It does not independently recreate all the knowledge contained in a pretrained model. Its effectiveness depends heavily on the quality and capabilities of the original model.

### 15.4 Different layers may need different ranks

Not all layers necessarily require the same adaptation capacity. Some may benefit from higher ranks than others. This motivates methods such as **AdaLoRA**, which dynamically allocates rank across model components.

---

## 16. Complete Mathematical Workflow

This section summarizes the complete LoRA training process.

**Step 1: Start with pretrained weights**

$$
W_0 \in \mathbb{R}^{d_{out} \times d_{in}}
$$

Freeze the original matrix.

**Step 2: Initialize the adapters**

$$
A \sim \mathcal{N}(0, \sigma^2), \qquad B = 0
$$

**Step 3: Calculate the forward pass**

$$
y = W_0 x + \frac{\alpha}{r} BAx
$$

**Step 4: Calculate the loss**

$$
\mathcal{L} = \mathcal{L}(y, y_{\text{target}})
$$

**Step 5: Calculate gradients**

Define $g = \dfrac{\partial \mathcal{L}}{\partial y}$. Then:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\, g\,(Ax)^{T}
$$

and:

$$
\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\, B^{T} g\, x^{T}
$$

**Step 6: Update the adapters**

$$
A_{t+1} = A_t - \eta \frac{\partial \mathcal{L}}{\partial A}
$$

$$
B_{t+1} = B_t - \eta \frac{\partial \mathcal{L}}{\partial B}
$$

**Step 7: Merge the adapters**

$$
W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA
$$

**Step 8: Perform inference**

$$
y = W_{\text{merged}}\, x
$$

The original pretrained parameters remain unchanged during adapter training.

---

## 17. Worked Mathematical Exercises

Use these exercises to test your understanding. Click each solution to expand it.

### Exercise 1: Parameter calculation

Suppose a weight matrix has dimensions:

$$
W \in \mathbb{R}^{2048 \times 2048}
$$

The LoRA rank is $r = 16$. Calculate:

1. The number of parameters in the original matrix
2. The number of LoRA parameters
3. The parameter reduction ratio

<details>
<summary><b>Solution</b></summary>

Full fine-tuning:

$$
P_{\text{full}} = 2048^2 = 4{,}194{,}304
$$

LoRA:

$$
P_{\text{LoRA}} = 16\,(2048 + 2048) = 65{,}536
$$

Reduction ratio:

$$
\frac{4{,}194{,}304}{65{,}536} = 64
$$

**Answer:** 64 times fewer trainable parameters.

</details>

### Exercise 2: Matrix multiplication

Given:

$$
A = \begin{bmatrix} 1 & 2 \end{bmatrix},
\qquad
B = \begin{bmatrix} 3 \\ 4 \end{bmatrix}
$$

Calculate $BA$.

<details>
<summary><b>Solution</b></summary>

$$
BA =
\begin{bmatrix} 3 \\ 4 \end{bmatrix}
\begin{bmatrix} 1 & 2 \end{bmatrix}
=
\begin{bmatrix}
3 & 6 \\
4 & 8
\end{bmatrix}
$$

The resulting matrix has rank 1.

</details>

### Exercise 3: LoRA scaling

Suppose $r = 8$ and $\alpha = 16$. Calculate the scaling factor.

<details>
<summary><b>Solution</b></summary>

$$
s = \frac{\alpha}{r} = \frac{16}{8} = 2
$$

The LoRA update is multiplied by 2.

</details>

### Exercise 4: Gradient interpretation

Given the LoRA gradient equation:

$$
\frac{\partial \mathcal{L}}{\partial A} = s \, B^{T} g \, x^{T}
$$

What happens when $B = 0$?

<details>
<summary><b>Solution</b></summary>

Substituting:

$$
\frac{\partial \mathcal{L}}{\partial A} = s\,(0)^{T} g\, x^{T} = 0
$$

Initially, $A$ receives no gradient. However, $B$ can receive a gradient because:

$$
\frac{\partial \mathcal{L}}{\partial B} = s \, g \, (Ax)^{T}
$$

This explains the behavior of the standard LoRA initialization.

</details>

### Exercise 5: SVD approximation

Suppose the singular values of a matrix are:

$$
\sigma_1 = 10, \qquad \sigma_2 = 5, \qquad \sigma_3 = 2
$$

Calculate the Frobenius approximation error when using a rank-2 approximation.

<details>
<summary><b>Solution</b></summary>

The Eckart–Young theorem gives:

$$
\lVert M - M_2 \rVert_F = \sqrt{\sum_{i=3}^{3} \sigma_i^2} = \sqrt{2^2} = 2
$$

**Answer:** the error is 2.

</details>

---

## 18. Glossary

| Term | Definition |
|:-----|:-----------|
| **LoRA** | Low-Rank Adaptation |
| **PEFT** | Parameter-Efficient Fine-Tuning |
| **LLM** | Large Language Model |
| **Weight matrix** | Matrix containing learned neural network parameters |
| **Rank** | Number of linearly independent rows or columns |
| **Low-rank factorization** | Representing a matrix as a product of smaller matrices |
| **SVD** | Singular Value Decomposition |
| **Intrinsic dimensionality** | Effective dimensionality of a parameter space relevant to a task |
| **Gradient descent** | Optimization algorithm that updates parameters using gradients |
| **Learning rate** | Controls the magnitude of parameter updates |
| **Adapter** | Additional trainable component attached to a pretrained model |
| **Quantization** | Representing numerical values using fewer bits |
| **QLoRA** | Quantized Low-Rank Adaptation |
| **Attention** | Mechanism that allows tokens to exchange contextual information |
| **Query** | Attention projection representing what a token searches for |
| **Key** | Attention projection used for matching |
| **Value** | Attention projection carrying information |
| **Rank hyperparameter** | Controls the maximum rank of the LoRA update |

---

## 19. References

### Primary research

1. Hu, E. J. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* International Conference on Learning Representations (ICLR 2022). <https://arxiv.org/abs/2106.09685>
2. Dettmers, T. et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* <https://arxiv.org/abs/2305.14314>
3. Eckart, C. and Young, G. (1936). *The Approximation of One Matrix by Another of Lower Rank.* Psychometrika. Foundational work on optimal low-rank matrix approximation.
4. Aghajanyan, A. et al. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* <https://arxiv.org/abs/2012.13255>
5. Zhang, Q. et al. (2023). *AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning.* <https://arxiv.org/abs/2303.10512>

### Recommended study sequence

To develop a deeper mathematical understanding, study these topics in order:

1. **Linear algebra:** vectors, matrices, matrix multiplication, rank
2. **Matrix factorization:** low-rank approximation and SVD
3. **Neural networks:** forward propagation and backpropagation
4. **Optimization:** gradient descent, Adam, and loss functions
5. **Transformer architecture:** self-attention and projection matrices
6. **Parameter-efficient fine-tuning:** LoRA, QLoRA, and AdaLoRA

---

## Final Takeaway

The central mathematical insight behind LoRA is:

$$
W_{\text{adapted}} = W_0 + \frac{\alpha}{r} BA
$$

Instead of learning an unrestricted update to a large pretrained weight matrix, LoRA learns a **low-rank approximation** using two smaller trainable matrices. It achieves parameter efficiency by restricting the space in which task-specific changes can occur.

> LoRA does not make the original neural network smaller. It makes the space in which we learn task-specific modifications much smaller.

That is the fundamental idea behind Low-Rank Adaptation.