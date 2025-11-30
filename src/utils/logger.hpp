#pragma once
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace vvault::utils {

enum class LogLevel { DEBUG, INFO, WARN, ERROR };

/**
 * @brief Simple logger utility
 */
class Logger {
public:
  static void log(LogLevel level, const std::string &message) {
    auto now = std::chrono::system_clock::now();
    auto time = std::chrono::system_clock::to_time_t(now);

    std::cout << "["
              << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S")
              << "] ";

    switch (level) {
    case LogLevel::DEBUG:
      std::cout << "[DEBUG] ";
      break;
    case LogLevel::INFO:
      std::cout << "[INFO] ";
      break;
    case LogLevel::WARN:
      std::cout << "[WARN] ";
      break;
    case LogLevel::ERROR:
      std::cout << "[ERROR] ";
      break;
    }

    std::cout << message << std::endl;
  }

  static void debug(const std::string &msg) { log(LogLevel::DEBUG, msg); }
  static void info(const std::string &msg) { log(LogLevel::INFO, msg); }
  static void warn(const std::string &msg) { log(LogLevel::WARN, msg); }
  static void error(const std::string &msg) { log(LogLevel::ERROR, msg); }
};

} // namespace vvault::utils
