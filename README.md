# VectorVault

VectorVault is a high-performance, in-memory vector similarity search engine built from scratch in C++20. It implements the Hierarchical Navigable Small World (HNSW) algorithm for efficient approximate nearest neighbor (ANN) search, optimized with SIMD intrinsics for modern hardware.

This project demonstrates a production-grade implementation of vector search technology, achieving throughput exceeding 23,000 queries per second (QPS) with 100% recall on benchmark datasets.

## Key Features

*   **Core Engine**: Custom implementation of HNSW graph-based indexing with configurable parameters (M, ef_construction, ef_search).
*   **Performance**:
    *   **SIMD Optimization**: Hand-tuned ARM NEON and x86 AVX2 intrinsics for distance metrics (L2, Cosine, Dot Product), delivering 4x speedup over scalar implementations.
    *   **Concurrency**: Thread-safe architecture using reader-writer locks (`std::shared_mutex`) to support high-throughput concurrent searches.
    *   **Memory Management**: Efficient memory layout and custom node structures.
*   **Networking**: Built-in TCP server with a JSON-based protocol for cross-language integration.
*   **Client Support**: Python client library for seamless integration with ML pipelines (NumPy support).
*   **Reliability**: Comprehensive test suite with 100% code coverage across unit, integration, and concurrency tests.

## Performance Benchmarks

Benchmarks run on Apple M1 Pro (ARM64) with 8 threads:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Throughput (QPS)** | **23,832** | 8 concurrent threads, 128-dim vectors |
| **Latency** | 0.11 ms | Average per query (k=10) |
| **Recall@10** | 100% | Perfect accuracy on validation set |
| **Insert Speed** | 0.25 ms | Per vector (single-threaded) |

*Note: Performance scales linearly with thread count up to hardware limits.*

## Architecture

VectorVault is built with a modular architecture emphasizing separation of concerns and performance:

*   **`src/core/`**: The heart of the engine. Contains the `HNSWIndex` class, node structures, and priority queues.
*   **`src/server/`**: TCP server implementation handling concurrent client connections and JSON protocol parsing.
*   **`src/utils/`**: High-performance logging and timing utilities.
*   **`python/`**: Client library implementation.

## Build Instructions

### Prerequisites
*   C++20 compliant compiler (Clang 10+, GCC 10+, MSVC 19.29+)
*   CMake 3.15+
*   nlohmann/json (automatically handled or installed via package manager)

### Building from Source

```bash
mkdir build && cd build
cmake ..
make -j8
```

This will produce the following executables:
*   `server`: The VectorVault TCP server.
*   `demo`: A comprehensive benchmarking and demonstration tool.
*   `test_*`: Unit and integration tests.

## Usage

### Running the Server

Start the server on port 8080 with 128-dimensional vectors:

```bash
./build/server 128 8080
```

### Python Client Example

```python
from vectorvault_client import VectorVaultClient
import numpy as np

# Connect to server
with VectorVaultClient('localhost', 8080) as client:
    # Insert vectors
    for i in range(1000):
        vec = np.random.randn(128).tolist()
        client.insert(i, vec)

    # Search
    query = np.random.randn(128).tolist()
    results = client.search(query, k=5)
    
    print(f"Found {len(results)} neighbors:")
    for id, dist in results:
        print(f"ID: {id}, Distance: {dist}")
```

## Testing

Run the full test suite to verify correctness and performance:

```bash
cd build
ctest --output-on-failure
```

## License

MIT License. See [LICENSE](LICENSE) for details.
