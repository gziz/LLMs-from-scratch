 Requirements Summary: Tensor Shape Visualization Tool

  End Goal

  A tool that helps you deeply understand LLM/transformer code by visualizing tensor shapes and transformations, so you can:
  - Grok the algorithms (multi-head attention, KV cache, etc.)
  - Track shapes through matrix multiplications and transformations
  - Understand how the same code behaves differently in different scenarios (prefill vs decode, train vs inference)
  - Map visualizations back to the original source code

  ---
  Core Requirements

  | Requirement          | Details                                                                                  |
  |----------------------|------------------------------------------------------------------------------------------|
  | Output format        | Interactive HTML diagrams                                                                |
  | Code mapping         | Each node must link to source code (line number + code snippet)                          |
  | Variable names       | Show original variable names from the code (e.g., keys_new, queries)                     |
  | Shapes               | Show tensor shapes at each step, both input and output                                   |
  | Edge labels          | Show variable name + shape on edges between nodes                                        |
  | Runtime accuracy     | Use actual concrete shapes, not just symbolic (e.g., (1, 5, 768) not just (B, T, D))     |
  | Multiple scenarios   | Support different inputs to see how shapes differ (prefill vs decode)                    |
  | Hierarchy/grouping   | Show which operations belong to which module/class (e.g., ops inside MultiHeadAttention) |
  | Scope                | Full transformer architecture, including tensor ops (.view(), @, .transpose())           |
  | No code modification | Tool should work without modifying the model code                                        |

  ---
  Visual Requirements

  - Left-to-right graph layout
  - Hierarchical grouping - show that W_key, W_value, W_query are inside MultiHeadAttention
  - Dataflow edges - show actual data dependencies (not just execution order)
  - Fan-out/fan-in - same tensor feeding multiple ops should show as multiple edges
  - Color coding - different colors for different operation types
  - Click-to-inspect - click a node to see details in side panel

  ---
  Sample File for testing
  Below I'm sharing a good example file to use as the shapes of the MultiHeadAttention can vary depending on whether we are in prefill or decode mode.
  /Users/gziz/Dev/toremove/LLMs-from-scratch/ch04/03_kv-cache/gpt_with_kv_cache.py

  This file contains:
  - MultiHeadAttention with KV cache
  - TransformerBlock, GPTModel
  - Good test case because it has use_cache flag that changes behavior/shapes

  Key Insight You Want to Capture

  For KV cache specifically, you want to see:
  - Prefill: Q, K, V all have shape (B, T, H, D) where T = prompt length
  - Decode: Q has shape (B, 1, H, D) but K, V grow to (B, T+1, H, D) from cache
  - The attention scores change from (B, H, T, T) to (B, H, 1, T+1)

  This difference is only visible at runtime with concrete shapes, which is why runtime tracing is essential


How to test
This task requires you to make changes in the Python scripts, generate the HTML file, and open the file in your browser to visualize the diagram, ensuring that it makes sense and is correct.

For the generated diagrams using the sample file ch04/03_kv-cache/gpt_with_kv_cache.py, you should make sure they match the mermaid generated diagrams I have manually generated.
These diagrams are a good point of reference of what the end diagrams should look like, they are based on the sample file.
