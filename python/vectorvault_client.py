#!/usr/bin/env python3
"""
VectorVault Python Client
Simple client library for connecting to VectorVault server
"""

import json
import socket
from typing import List, Tuple, Optional
import numpy as np


class VectorVaultClient:
    """Client for VectorVault server"""
    
    def __init__(self, host: str = "localhost", port: int = 8080):
        """
        Initialize client
        
        Args:
            host: Server hostname
            port: Server port
        """
        self.host = host
        self.port = port
        self.socket = None
    
    def connect(self):
        """Connect to server"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.connect((self.host, self.port))
    
    def close(self):
        """Close connection"""
        if self.socket:
            self.socket.close()
            self.socket = None
    
    def _send_request(self, request: dict) -> dict:
        """Send request and receive response"""
        if not self.socket:
            raise RuntimeError("Not connected to server")
        
        # Send request
        request_str = json.dumps(request) + "\n"
        self.socket.sendall(request_str.encode())
        
        # Receive response
        response_data = b""
        while b"\n" not in response_data:
            chunk = self.socket.recv(4096)
            if not chunk:
                raise ConnectionError("Connection closed by server")
            response_data += chunk
        
        # Parse response
        response = json.loads(response_data.decode())
        
        if not response.get("success"):
            error = response.get("error", "Unknown error")
            raise RuntimeError(f"Server error: {error}")
        
        return response
    
    def insert(self, vector_id: int, vector: List[float]):
        """
        Insert a vector
        
        Args:
            vector_id: Unique ID for the vector
            vector: Vector data as list of floats
        """
        request = {
            "type": "insert",
            "id": vector_id,
            "vector": vector
        }
        return self._send_request(request)
    
    def search(self, query: List[float], k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for nearest neighbors
        
        Args:
            query: Query vector
            k: Number of neighbors to return
            
        Returns:
            List of (id, distance) tuples
        """
        request = {
            "type": "search",
            "vector": query,
            "k": k
        }
        response = self._send_request(request)
        
        results = []
        for item in response.get("results", []):
            results.append((item["id"], item["distance"]))
        
        return results
    
    def size(self) -> int:
        """Get number of vectors in index"""
        request = {"type": "size"}
        response = self._send_request(request)
        return response.get("size", 0)
    
    def ping(self) -> bool:
        """Health check"""
        try:
            request = {"type": "ping"}
            self._send_request(request)
            return True
        except:
            return False
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def main():
    """Example usage"""
    print("VectorVault Python Client Example")
    print("=" * 40)
    
    # Connect to server
    with VectorVaultClient() as client:
        print("✓ Connected to server")
        
        # Ping
        if client.ping():
            print("✓ Server is healthy")
        
        # Insert some vectors
        print("\nInserting 10 random vectors...")
        for i in range(10):
            vector = np.random.randn(128).tolist()
            client.insert(i, vector)
        print(f"✓ Inserted {client.size()} vectors")
        
        # Search
        print("\nSearching for 5 nearest neighbors...")
        query = np.random.randn(128).tolist()
        results = client.search(query, k=5)
        
        print("Results:")
        for idx, (vec_id, distance) in enumerate(results, 1):
            print(f"  {idx}. ID={vec_id}, distance={distance:.4f}")
    
    print("\n✓ Example complete!")


if __name__ == "__main__":
    main()
