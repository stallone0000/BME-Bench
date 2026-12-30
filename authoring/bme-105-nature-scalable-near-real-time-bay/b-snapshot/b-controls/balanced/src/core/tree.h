#pragma once
#include <stack>
#include <vector>
#include <utility>
namespace forest {

using Node_index = int;

inline constexpr Node_index k_no_node = -1;

template<typename T, typename Alloc = std::allocator<T>>
using Node_vector = std::vector<T, Alloc>;

template<typename Child_indices>
struct Node {
  Node_index parent{k_no_node};
  Child_indices children{};

  auto is_inner_node() const -> bool { return not children.empty(); }
  auto is_tip() const -> bool { return children.empty(); }

  auto operator<=>(const Node& that) const = default;
};
template<typename N>
concept Node_like = requires(N node){

  []<typename C>(const Node<C>&){}(node);
};

template<Node_like Node, template<typename> typename Alloc = std::allocator>
struct Tree {
  Node_index root;
  Node_vector<Node, Alloc<Node>> nodes;

  explicit(false) Tree(const Alloc<Node>& alloc = {}) : root{k_no_node}, nodes{alloc} {}
  explicit Tree(Node_vector<Node, Alloc<Node>> nodes) : root{k_no_node}, nodes{std::move(nodes)} {}
  explicit Tree(Node_index num_nodes, const Alloc<Node>& alloc = {})
      : root{k_no_node}, nodes(num_nodes, Node{}, alloc) {}

  auto size() const -> Node_index { return std::ssize(nodes); }
  auto empty() const -> bool { return nodes.empty(); }

  auto at(Node_index i) -> Node& { return nodes.at(i); }
  auto at(Node_index i) const -> const Node& { return nodes.at(i); }

  auto at_parent_of(Node_index i) -> Node& { return at(at(i).parent); }
  auto at_parent_of(Node_index i) const -> const Node& { return at(at(i).parent); }

  auto at_root() -> Node& { return at(root); }
  auto at_root() const -> const Node& { return at(root); }

  auto add_node(const Node& node) -> Node_index {
    auto new_node_index = std::ssize(nodes);
    nodes.push_back(node);
    return new_node_index;
  }
  auto add_node(Node&& node = {}) -> Node_index {
    auto new_node_index = std::ssize(nodes);
    nodes.push_back(std::move(node));
    return new_node_index;
  }
};
template<typename T>
concept Tree_like = requires(T tree){

  []<typename N, template<typename> typename A>(const Tree<N,A>&){}(tree);
};

namespace detail {
struct Node_visitation { Node_index node; int children_so_far; };
};
auto traversal(const Tree_like auto& tree) -> std::vector<detail::Node_visitation> {
  std::vector<detail::Node_visitation> order;
  if (tree.empty()) return order;

  auto work_stack = std::stack<detail::Node_visitation>{};
  work_stack.emplace(tree.root, -1);

  while (not work_stack.empty()) {
    auto [node, children_so_far] = work_stack.top();
    work_stack.pop();

    if (children_so_far != -1) {
      order.push_back({node, children_so_far});
    } else {
      const auto& children = tree.at(node).children;
      auto num_children = std::ssize(children);
      work_stack.emplace(node, num_children);
      for (auto i = num_children - 1; i >= 0; --i) {
        work_stack.emplace(children[i], -1);
        work_stack.emplace(node, i);
      }
    }
  }
  return order;
}
struct Phylo_node : Node<std::vector<int>> {
  double t{};
  bool missing{};
  std::vector<double> flips;
};
using Phylo_tree = Tree<Phylo_node>;
}
