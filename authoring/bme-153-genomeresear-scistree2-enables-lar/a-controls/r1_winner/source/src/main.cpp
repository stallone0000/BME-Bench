#include "Search.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

int main(int argc, char **argv) {
    try {
        bool verbose = false, nj = false, spr = true, reroot = false;
        int iterations = 1000, threads = 1;
        std::string path, initial;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-v") verbose = true;
            else if (arg == "-n") nj = true;
            else if (arg == "-r") spr = true;
            else if (arg == "-q") spr = false;
            else if (arg == "-u") reroot = true;
            else if (arg == "-s" || arg == "-T" || arg == "-i") {
                if (++i == argc) throw std::runtime_error("Missing value for " + arg);
                if (arg == "-i") initial = argv[i];
                else if (arg == "-s") iterations = std::stoi(argv[i]);
                else threads = std::stoi(argv[i]);
            } else if (path.empty() && arg.front() != '-') path = arg;
            else throw std::runtime_error("Unexpected argument " + arg);
        }
        if (path.empty() || iterations < 1 || threads < 1)
            throw std::runtime_error("Usage: clt_engine [-v] [-n|-q|-r] [-u] [-s iterations] [-T threads] [-i tree] input");
        const Matrix data(path);
        Tree tree = initial.empty() || nj ? neighbor_join(data, true) : read_tree(data.cells, initial);
        if (nj) {
            if (verbose) std::cout << "Initial tree from noisy genotypes: " << tree.print(tree.root, data.names) << ";\n";
            return 0;
        }
        if (initial.empty()) {
            Tree alternative = neighbor_join(data, false);
            if (certify(alternative, data, "") > certify(tree, data, ""))
                tree = std::move(alternative);
            if (spr) {
                alternative = likelihood_join(data);
                if (certify(alternative, data, "") > certify(tree, data, ""))
                    tree = std::move(alternative);
            }
        }
        tree = search(std::move(tree), data, spr, reroot, iterations, threads);
        const double likelihood = certify(tree, data, verbose ? path + ".genos.imp" : "");
        if (verbose) {
            std::cout << std::setprecision(16) << "Maximum log-likelihood: " << likelihood << '\n'
                      << "Constructed single cell phylogeny: " << tree.print(tree.root, data.names) << ";\n";
        }
    } catch (const std::exception &error) {
        std::cerr << "clt_engine: " << error.what() << '\n';
        return 1;
    }
}
