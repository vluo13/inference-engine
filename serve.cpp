#include <cstddef>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "hermes/model.h"
#include "hermes/DeviceType.h"

/**
 * Keeps the model loaded and generates for one prompt per line, used by frontend/server.py
 * stdin:  "<temperature> <max_length> <token> <token> ..."
 * stdout: "ready" once loaded, then "<token>,<token>,...\n" for each prompt, streamed by GPT2::generate
 */
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: serve <weights> [cpu|metal|cuda]\n";
        return 1;
    }

    std::string name = (argc > 2) ? argv[2] : "cuda";
    hermes::DeviceType device = hermes::DeviceType::CUDA;
    if (name == "cpu") {
        device = hermes::DeviceType::CPU;
    } else if (name == "metal") {
        device = hermes::DeviceType::METAL;
    } else if (name != "cuda") {
        std::cerr << "unknown device " << name << "\n";
        return 1;
    }

    try {
        hermes::GPT2 model = hermes::GPT2::load(argv[1], device);
        std::cout << "ready" << std::endl;

        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream in(line);
            float temperature = 0.0f;
            size_t max_length = 0;
            in >> temperature >> max_length;
            std::vector<int> tokens;
            for (int token = 0; in >> token;) {
                tokens.push_back(token);
            }
            if (!tokens.empty()) {
                model.generate(tokens, max_length, true, temperature);
            }
            std::cout << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "serve: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
