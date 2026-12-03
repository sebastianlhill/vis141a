Neurons project

AI is intelligence we cant comprehend, and I want to express that through visualizing the higher dimensional embeddings from tokens.

Using ggml library, to run local gpt-2 in c++.

Inside ggmls gpt-2 implementation, inside main-backend.cpp, we interface with function gpt2_graph.

Specifically, the transformer block, where it iterates of n_lyaers

Architecture:

main -> 
gpt2_eval -> 
gpt2_graph -> build graph 
-> compute graph -> obtain logits 
