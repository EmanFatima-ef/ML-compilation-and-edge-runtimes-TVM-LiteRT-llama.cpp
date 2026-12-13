# AI624 Assignment 5: Results

**Name:**  
**Student ID:**  
**Date:**

Answer every item under its task ID. Include results, tables (with units), plots (with labeled axes), and explanations. Quote only short IR or code excerpts here; put full dumps and logs in your ZIP. Export this file as `results.pdf` with the same content.

## Environment

- CPU model (`lscpu`), vCPU count, RAM:
- Python and package versions:
- llama.cpp tag, commit, and build flags:
- Changes to the setup (if any):

## Use of Generative AI Tools

State which tools you used and how, or state explicitly that you used none.


## Part A: Compiler-Generated Versus Library-Dispatched Kernels [50 marks]

### Task 1: Model Export and Graph Inspection [8 marks]

#### [T1.1]

> Report parameter counts, total operator nodes, and the 10 most frequent operators for each model.
>
> Which ATen operators implement one GPT-2 attention block?
>
> What changes, if any, were needed to export GPT-2?

*Answer:*



#### [T1.2]

> Include screenshots of one expanded ResNet-18 basic block and one expanded GPT-2 transformer block.
>
> Identify the residual connections, normalization layers, and the attention softmax.
>
> Predict which operators will dominate run time in each model and explain why. You will revisit this prediction in T2.4 and T3.2.

*Answer:*



### Task 2: Compiling With TVM [20 marks]

#### [T2.1]

> Show the Relax IR for one ResNet-18 block and one GPT-2 transformer block.
>
> Compare the number of Relax operators with the ATen count from T1.1 and explain any differences.
>
> What information does each Relax value carry (shape, data type)?

*Answer:*



#### [T2.2]

> Present the counts for both models as a table, one row per pass.
>
> For GPT-2, identify three fused `PrimFunc`s and list the original operators each one contains.
>
> Which operators were not fused, and why? Refer to the operator patterns assigned by `AnnotateTIROpPattern`.

*Answer:*



#### [T2.3]

> Show annotated TensorIR excerpts and generated-code excerpts.
>
> Which vector instructions appear in the generated code? How did applying a schedule change the code and the kernel's latency, and why?

*Answer:*



#### [T2.4]

> Report correctness results, a latency table, the five most expensive kernels per model, and the fraction of time spent in convolution or matrix-multiplication kernels.
>
> Was your prediction from T1.2 correct?

*Answer:*



### Task 3: Converting and Running With LiteRT [14 marks]

#### [T3.1]

> Report operator histograms for both models. Find and show one example each of:
>
> - an operator the converter fused
> - an operator decomposed into several LiteRT operators
> - an inserted layout change or transpose
>
> List the conversion stages reported in the converter's log.
>
> Where does MLIR appear in this pipeline, and why is it not visible in the `.tflite` file?

*Answer:*



#### [T3.2]

> Report a latency table for both configurations.
>
> Which operators were delegated to XNNPACK, and which fell back to built-in kernels? Show the five most expensive operators per model.
>
> How many delegate partitions were created, and why does the number of partitions matter?

*Answer:*



#### [T3.3]

> Present the results in one table.
>
> How did the graph change after quantization? Use Model Explorer.
>
> Did quantization help ResNet-18 or GPT-2 more? Explain why.

*Answer:*



### Task 4: Comparing the Two Stacks [8 marks]

#### [T4.1]

> For both models, fill in the table comparing TVM and LiteRT at five levels: framework graph, high-level IR, lowered IR, kernels, and dispatch/profile.
>
> For each level, state the artifact produced, the number of operators or kernels, and how you inspected it.

*Answer:*



#### [T4.2]

> Present one CPU latency table (2 threads, batch size 1) covering both models: PyTorch eager, TVM, LiteRT FP32, and LiteRT INT8. Include compilation and conversion times.

*Answer:*



#### [T4.3]

> Compare compiler-generated and library-dispatched kernels:
>
> - Which approach was faster for ResNet-18, and which for GPT-2? Support your answer with the profiles from T2.4 and T3.2.
> - Which decisions does each system make at compile or conversion time, and which at load or run time?
> - If your model contained a new operator that XNNPACK does not support, which stack would you choose, and why?

*Answer:*



## Part B: Inside an LLM Runtime With llama.cpp [50 marks]

### Task 5: GGUF and Block Quantization [12 marks]

#### [T5.1]

> Map Hugging Face tensor names to GGUF tensor names, and note any tensors that were transposed or reshaped.
>
> In a table, compare what is stored in the GGUF file, the `.tflite` file (Task 3), and the TVM executable (Task 2): weights, graph, generated code, tokenizer, and hyperparameters.
>
> Where does llama.cpp's compute graph come from, given that it is not stored in the file?

*Answer:*



#### [T5.2]

> Describe the block layout of each format, including how 4-bit values are packed into bytes, and include your dequantization code.
>
> For each format, report the maximum absolute error, RMSE, and relative error for each class of weight tensor (attention, MLP, embeddings).
>
> Show the agreement with the reference dequantizer.

*Answer:*



#### [T5.3]

> Calculate by hand the effective bits per weight of `Q8_0`, `Q4_0`, and `Q4_K`, using the block structures.
>
> Predict each file's size, then compare your predictions with the actual sizes.
>
> Show the tensor-type histogram of each file and explain the remaining differences.

*Answer:*



### Task 6: The ggml Graph [6 marks]

#### [T6.1]

> Count the operators in one transformer block by type.
>
> Compare this count with the Relax count after `FuseTIR` (T2.2) and the LiteRT count (T3.1).
>
> Where did TVM fuse operators that ggml runs separately? Where does ggml use a single hand-fused operator instead?

*Answer:*



### Task 7: Roofline Analysis of Prefill and Decode [15 marks]

#### [T7.1]

> Show the bandwidth measurement, your bytes-per-token calculation, and a table of predicted decode speeds.
>
> Calculate the arithmetic intensity of decode and of prefill with a 512-token prompt.

*Answer:*



#### [T7.2]

> Present the measurements in a table, and plot predicted against measured decode speed.
>
> Plot prompt-processing and decode throughput against bits per weight.

*Answer:*



#### [T7.3]

> Use your measurements to show which phase is memory-bound and which is compute-bound.
>
> Why does quantization speed up decode more than prefill?
>
> What fraction of the bandwidth bound did you reach, and what accounts for the gap?
>
> Did any GPT-2 configuration exceed your bandwidth bound? Explain using the CPU cache sizes reported by `lscpu`.

*Answer:*



### Task 8: Accuracy, Size, and Speed [9 marks]

#### [T8.1]

> Report perplexity, file size, and CPU decode speed (from T7.2 or new measurements) in one table.
>
> Plot perplexity against file size and against decode speed, and identify the Pareto-optimal formats.

*Answer:*



#### [T8.2]

> Compare perplexity with and without the importance matrix.
>
> Why does calibration matter more as the number of bits decreases?

*Answer:*



### Task 9: Deploying Under a Budget [8 marks]

#### [T9]

> Show your candidate list, calculated and measured memory, decode speeds, and perplexities.
>
> Justify your final choice.
>
> Which constraint was binding? How accurate was your memory calculation, and what did it miss?

*Answer:*
