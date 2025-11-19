# Inference Optimization and Model Quantization

---

## Module Overview

This module introduces techniques for optimizing large language model (LLM) inference through quantization, sparsification, and efficient model packaging. Participants will learn both theoretical foundations and practical implementation.

---

## Module 1: Foundations of Model Compression (20 minutes)

### 1.1 Introduction to Quantization (8 minutes)
- What is quantization and why it matters
- Components to quantize:
  - Weight quantization
  - Activation quantization
  - KV cache quantization
- Precision formats: FP32 → FP16 → INT8 → INT4
- Expected speedups and memory savings

### 1.2 Quantization Techniques (8 minutes)
- **Symmetric vs. Asymmetric quantization**
  - Scale-only vs. scale + zero-point
  - Trade-offs and use cases
- **Granularity levels**
  - Per-tensor quantization
  - Per-channel quantization
  - Group quantization

### 1.3 Common Challenges (4 minutes)
- Outlier activations and their impact
- Saturation and clipping errors

**Learning Check:** Quick quiz on quantization concepts

---

## Module 2: Post-Training Quantization Methods (25 minutes)

### 2.1 Simple PTQ Approaches (5 minutes)
- **Static quantization**
  - Calibration sets and data requirements
  - Per-channel scales

### 2.2 Advanced PTQ Algorithms (10 minutes)
- **GPTQ (GPT Quantization)**
- **AWQ (Activation-aware Weight Quantization)**
- **SmoothQuant**
- **SparseGPT**

### 2.3 Hands-On Exercise 1: Introduction to LLM-Compressor (10 minutes)
**Jupyter Notebook: `01_intro_llm_compressor.ipynb`**
- Install and configure llm-compressor
- Load a small pre-trained model (GPT-2 or similar from HuggingFace)
- Explore llm-compressor's quantization configuration options
- Apply simple INT8 quantization
- Save and load quantized models

---

## Module 3: LLM-Compressor and Advanced PTQ (20 minutes)

### 3.1 Introduction to LLM-Compressor (5 minutes)
- Overview of llm-compressor from vLLM project
- Supported PTQ algorithms (GPTQ, AWQ, SmoothQuant)
- Compression recipes and presets
- Use cases for production deployment

### 3.2 Hands-On Exercise 2: Advanced Quantization with LLM-Compressor (15 minutes)
**Jupyter Notebook: `02_advanced_quantization.ipynb`**
- Apply GPTQ quantization using llm-compressor
- Configure INT4 weight quantization with group sizes
- Experiment with calibration data and sample counts
- Compare different quantization recipes (W8A8, W4A16, etc.)
- Export quantized models in different formats

---

## Module 4: Hardware and Model Formats (20 minutes)

### 4.1 Hardware Considerations (8 minutes)
- **GPU capabilities**
  - INT8/FP8/INT4 support (Ampere, Hopper architectures)
  - Tensor Cores and quantized operations
- **Performance bottlenecks**
  - Memory bandwidth vs. compute bound
  - Where quantization helps most
- **KV-cache optimization**
  - KV-cache quantization strategies
  - Paged attention and memory efficiency
- **Performance metrics explained**
  - **TTFT (Time To First Token)**: Measures prefill latency, critical for perceived responsiveness
  - **ITL (Inter-Token Latency)**: Measures decode speed, determines generation throughput
  - How quantization affects each metric differently

### 4.2 Model Formats and Packaging (7 minutes)
- **GGUF (GPT-Generated Unified Format)**
  - Designed for llama.cpp ecosystem
  - Quantized weight packing schemes
  - CPU-optimized inference
- **SafeTensors**
  - Hugging Face native format
  - Memory-mapped loading
  - Safe deserialization
  - Quantization metadata storage
- **ModelCards**
  - Documenting quantization decisions
  - Reproducibility and transparency

### 4.3 Hands-On Exercise 3: Performance Comparison Workshop (5 minutes)
**Interactive UI Exercise: Pre-deployed Models**

Attendees will use a provided UI to test pre-deployed models and compare performance:

**Setup:**
- Two versions of the same model running side-by-side:
  - Unquantized baseline (FP16 or FP32)
  - Quantized version (INT8 or INT4) created with llm-compressor

**Activities:**
- Test identical prompts against both model versions
- Record and compare key performance metrics:
  - **TTFT (Time To First Token)**: Prefill latency - how quickly first token appears
  - **ITL (Inter-Token Latency)**: Decode speed - tokens generated per second
  - **Memory Footprint**: RAM/VRAM consumption during inference
  - **Model Size**: Storage requirements (disk space)
- Compare output quality side-by-side for the same prompts
- Test with various prompt lengths to observe scaling behavior

**Analysis:**
- Calculate compression ratio: `unquantized_size / quantized_size`
- Calculate speedup factors for TTFT and ITL
- Assess accuracy degradation (if any) through qualitative comparison
- Discuss the performance/quality trade-off for different use cases
- Identify scenarios where quantization provides maximum benefit

---

## Module 5: Evaluation and Benchmarking (25 minutes)

### 5.1 Evaluation Fundamentals (5 minutes)
- **How benchmarks work**
  - Few-shot vs. zero-shot evaluation
  - Prompt formatting and sensitivity
- **Balancing the triad**
  - Accuracy vs. model size vs. inference speed
  - Pareto frontiers in practice

### 5.2 Common Metrics and Benchmarks (5 minutes)
- **Perplexity**: language modeling quality
- **Task-specific benchmarks:**
  - MMLU (Massive Multitask Language Understanding)
  - HellaSwag (commonsense reasoning)
  - ARC (question answering)
  - Winogrande (coreference resolution)
  - GSM8K (math reasoning)
  - HumanEval & MBPP (code generation)

### 5.3 Hands-On Exercise 4: Evaluation with lm-evaluation-harness (15 minutes)
**Jupyter Notebook: `04_evaluation.ipynb`**
- Introduction to lm-evaluation-harness (https://github.com/EleutherAI/lm-evaluation-harness)
- Connect to pre-deployed models via provided URLs:
  - Unquantized baseline model endpoint
  - Quantized model endpoint (created with llm-compressor)
- Configure and run evaluations:
  - Select appropriate tasks for small models (HellaSwag, Winogrande, ARC-easy)
  - Set up task parameters and batch sizes
  - Configure API-based model inference
- Compare benchmark scores (base vs. quantized):
  - Task accuracy metrics
  - Perplexity measurements

---

## Wrap-Up and Q&A (10 minutes)

- Key takeaways recap
- Resources for further learning
- Open discussion and questions

---

## Additional Resources

### Documentation
- [llama.cpp GGUF specification](https://github.com/ggerganov/llama.cpp)
- [Hugging Face Optimum documentation](https://huggingface.co/docs/optimum)
- [LLM-Compressor GitHub](https://github.com/vllm-project/llm-compressor)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

### Papers
- GPTQ: [Frantar et al., 2023](https://arxiv.org/abs/2210.17323)
- AWQ: [Lin et al., 2023](https://arxiv.org/abs/2306.00978)
- SmoothQuant: [Xiao et al., 2022](https://arxiv.org/abs/2211.10438)
- SparseGPT: [Frantar & Alistarh, 2023](https://arxiv.org/abs/2301.00774)

### Tools and Frameworks
- PyTorch Quantization: https://pytorch.org/docs/stable/quantization.html
- ONNX Runtime: https://onnxruntime.ai/
- llama.cpp: https://github.com/ggerganov/llama.cpp

---

## Hands-On Exercises

All hands-on exercises use **llm-compressor** as the primary tool:

1. **01_intro_llm_compressor.ipynb** - Introduction to llm-compressor and basic quantization
2. **02_advanced_quantization.ipynb** - Advanced quantization techniques (GPTQ, INT4, calibration)
3. **Performance Comparison Workshop** - Interactive UI testing pre-deployed models (unquantized vs. quantized)
   - Measure TTFT (Time To First Token)
   - Measure ITL (Inter-Token Latency)
   - Compare memory footprint and model sizes
   - Evaluate output quality trade-offs
4. **04_evaluation.ipynb** - Model evaluation and benchmarking with llm-compressor

**Note:** Jupyter notebook exercises are designed to run on CPU-only hardware using small models (< 1B parameters) to ensure reasonable execution times.

---

## Prerequisites Setup

**Pre-configured Environment:** A complete workbench environment will be provided with all necessary dependencies pre-installed, including:
- llm-compressor (https://github.com/vllm-project/llm-compressor)
- PyTorch, Transformers, and supporting libraries
- Jupyter Notebook environment
- lm-evaluation-harness
- Pre-downloaded model checkpoints for exercises

**No setup required** - attendees can start immediately with the hands-on exercises.
