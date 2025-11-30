#include "server/server.hpp"
#include "utils/logger.hpp"
#include <csignal>
#include <iostream>

using namespace vvault;

std::unique_ptr<server::VectorVaultServer> g_server;

void signal_handler(int signal) {
  if (signal == SIGINT || signal == SIGTERM) {
    utils::Logger::info("Shutting down server...");
    if (g_server) {
      g_server->stop();
    }
    exit(0);
  }
}

int main(int argc, char **argv) {
  // Parse arguments
  size_t dimension = 128;
  uint16_t port = 8080;

  if (argc > 1) {
    dimension = std::stoul(argv[1]);
  }
  if (argc > 2) {
    port = std::stoul(argv[2]);
  }

  std::cout << "VectorVault Server\n";
  std::cout << "==================\n";
  std::cout << "Dimension: " << dimension << "\n";
  std::cout << "Port: " << port << "\n\n";

  // Set up signal handlers
  signal(SIGINT, signal_handler);
  signal(SIGTERM, signal_handler);

  try {
    g_server = std::make_unique<server::VectorVaultServer>(dimension, port);
    g_server->start();

    utils::Logger::info("Server ready. Press Ctrl+C to stop.");

    // Keep main thread alive
    while (g_server->is_running()) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }

  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}
