# Recurrent Layers

Last updated: 2026-12-28

Simple RNN, LSTM, GRU, bidirectional recurrent layers, and recurrent stacks require rank-three inputs shaped as batch, time, and features. `return_sequences` determines whether the time dimension is retained; `return_state` exposes additional hidden/cell output ports for LSTM/GRU and those ports participate in output selection and serialization. Keras mappings expose recurrent activations, initializers, regularizers, constraints, dropout/state controls, and runtime options. LSTM and GRU parameter counts use standard gate multipliers when input feature size is concrete. Native exports follow Keras semantics: a bidirectional layer without `return_sequences` uses the final state of each direction, and `use_bias` applies on every backend. Options a native backend cannot run fail validation. The recurrent stack does not expose layer states.
