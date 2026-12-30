#ifndef CLT_SEARCH_HPP
#define CLT_SEARCH_HPP

#include <array>
#include <string>
#include <vector>

struct Matrix {
    int cells = 0, sites = 0;
    double baseline = 0;
    std::vector<std::string> names;
    std::vector<double> odds;
    explicit Matrix(const std::string &path);
};

struct Tree {
    int leaves, root, next;
    std::vector<std::array<int, 2>> children;
    std::vector<int> parent, order;
    explicit Tree(int n);
    int join(int a, int b);
    void refresh();
    void prune(int node);
    void graft(int node, int target, int junction);
    void reroot(int subtree, int edge);
    std::string print(int node, const std::vector<std::string> &names) const;
};

Tree read_tree(int n, const std::string &path);
Tree neighbor_join(const Matrix &input, bool soft);
Tree likelihood_join(const Matrix &input);
Tree search(Tree tree, const Matrix &input, bool spr, bool reroot, int iterations, int threads);
double certify(const Tree &tree, const Matrix &input, const std::string &path);

#endif
