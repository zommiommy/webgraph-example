# webgraph-example

An example of how to build and compress graphs using Rust's [webgraph](https://github.com/vigna/webgraph-rs) implementation.

## What it does

The `main.rs` file demonstrates two operations:

### 1. Building a BVGraph from edge pairs

`build_bvgraph` takes an iterator of `(source, target)` pairs, a node count, an output path, and a temp directory. It sorts, deduplicates, and compresses the edges into the BVGraph format using parallel compression.

```rust
let pairs = [(0, 0), (0, 1), (1, 0), (1, 2)].into_iter();
build_bvgraph(pairs, 3, "output/graph", "/tmp/work")?;
```

This produces `graph.graph`, `graph.offsets`, and `graph.properties`.

### 2. LLP compression

`llp_compress` takes an existing BVGraph and produces a reordered, better-compressed version using [Layered Label Propagation](https://arxiv.org/abs/0907.0859). The pipeline:

1. Build Elias-Fano index for random access
2. Compute BFS permutation
3. Apply BFS permutation
4. Symmetrize the graph (removing self-loops)
5. Build Elias-Fano + degree cumulative function for the symmetrized graph
6. Run LLP
7. Compose BFS + LLP permutations
8. Apply the composed permutation to the original graph

```rust
llp_compress("output/graph", "output/graph-llp", "/tmp/work")?;
```

## Building

Requires Rust 2024 edition (nightly).

```sh
cargo build --release
```

## Running

```sh
cargo run --release
```

The example builds a tiny 3-node graph from hardcoded edges, then runs the full LLP compression pipeline on it. All intermediate files are written to a temporary directory that is cleaned up on exit.
