// Copyright (c) 2020 Robert Vaser

#include "spoa/graph.hpp"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <stack>
#include <stdexcept>
#include <unordered_set>

namespace spoa {

Graph::Node::Node(std::uint32_t id, std::uint32_t code)
    : id(id),
      code(code),
      inedges(),
      outedges(),
      aligned_nodes() {
}

Graph::Node* Graph::Node::Successor(std::uint32_t label) const {
  for (const auto& it : outedges) {
    auto jt = std::find(it->labels.begin(), it->labels.end(), label);
    if (jt != it->labels.end()) {
      return it->head;
    }
  }
  return nullptr;
}

std::uint32_t Graph::Node::Coverage() const {
  std::unordered_set<std::uint32_t> labels;
  for (const auto& it : inedges) {
    std::copy(
        it->labels.begin(),
        it->labels.end(),
        std::inserter(labels, labels.end()));
  }
  for (const auto& it : outedges) {
    std::copy(
        it->labels.begin(),
        it->labels.end(),
        std::inserter(labels, labels.end()));
  }
  return labels.size();
}

Graph::Edge::Edge(
    Node* tail,
    Node* head,
    std::uint32_t label,
    std::uint32_t weight)
    : tail(tail),
      head(head),
      labels(1, label),
      weight(weight) {
}

void Graph::Edge::AddSequence(std::uint32_t label, std::uint32_t w) {
  labels.emplace_back(label);
  weight += w;
}

Graph::Graph()
    : num_codes_(0),
      coder_(256, -1),
      decoder_(256, -1),
      sequences_(),
      nodes_(),
      edges_(),
      rank_to_node_(),
      consensus_() {
}

Graph::Node* Graph::AddNode(std::uint32_t code) {
  nodes_.emplace_back(new Node(nodes_.size(), code));
  return nodes_.back().get();
}

void Graph::AddEdge(Node* tail, Node* head, std::uint32_t weight) {
  for (const auto& it : tail->outedges) {
    if (it->head == head) {
      it->AddSequence(sequences_.size(), weight);
      return;
    }
  }
  edges_.emplace_back(new Edge(tail, head, sequences_.size(), weight));
  tail->outedges.emplace_back(edges_.back().get());
  head->inedges.emplace_back(edges_.back().get());
}

Graph::Node* Graph::AddSequence(
    const char* sequence,
    const std::vector<std::uint32_t>& weights,
    std::uint32_t begin,
    std::uint32_t end) {
  if (begin == end) {
    return nullptr;
  }
  Node* prev = nullptr;
  for (std::uint32_t i = begin; i < end; ++i) {
    auto curr = AddNode(coder_[sequence[i]]);
    if (prev) {  // both nodes contribute to the weight
      AddEdge(prev, curr, weights[i - 1] + weights[i]);
    }
    prev = curr;
  }
  return nodes_[nodes_.size() - (end - begin)].get();
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const std::string& sequence,
    std::uint32_t weight) {
  AddAlignment(alignment, sequence.c_str(), sequence.size(), weight);
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const char* sequence, std::uint32_t sequence_len,
    std::uint32_t weight) {
  std::vector<std::uint32_t> weights(sequence_len, weight);
  AddAlignment(alignment, sequence, sequence_len, weights);
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const std::string& sequence,
    const std::string& quality) {
  AddAlignment(
      alignment,
      sequence.c_str(), sequence.size(),
      quality.c_str(), quality.size());
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const char* sequence, std::uint32_t sequence_len,
    const char* quality, std::uint32_t quality_len) {
  std::vector<std::uint32_t> weights;
  for (std::uint32_t i = 0; i < quality_len; ++i) {
    weights.emplace_back(quality[i] - 33);  // Phred quality
  }
  AddAlignment(alignment, sequence, sequence_len, weights);
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const std::string& sequence,
    const std::vector<std::uint32_t>& weights) {
  AddAlignment(alignment, sequence.c_str(), sequence.size(), weights);
}

void Graph::AddAlignment(
    const Alignment& alignment,
    const char* sequence, std::uint32_t sequence_len,
    const std::vector<std::uint32_t>& weights) {
  if (sequence_len == 0) {
    return;
  }
  if (sequence_len != weights.size()) {
    throw std::invalid_argument(
        "[spoa::Graph::AddAlignment] error: "
        "sequence and weights are of unequal size!");
  }

  for (std::uint32_t i = 0; i < sequence_len; ++i) {
    if (coder_[sequence[i]] == -1) {
      coder_[sequence[i]] = num_codes_;
      decoder_[num_codes_++] = sequence[i];
    }
  }

  if (alignment.empty()) {
    sequences_.emplace_back(AddSequence(sequence, weights, 0, sequence_len));
    TopologicalSort();
    return;
  }

  std::vector<std::uint32_t> valid;
  for (const auto& it : alignment) {
    if (it.second != -1) {
      if (it.second < 0 || it.second >= static_cast<std::int32_t>(sequence_len)) {  // NOLINT
        throw std::invalid_argument(
            "[spoa::Graph::AddAlignment] error: invalid alignment");
      }
      valid.emplace_back(it.second);
    }
  }
  if (valid.empty()) {
    throw std::invalid_argument(
        "[spoa::Graph::AddAlignment] error: missing sequence in alignment");
  }

  // add unaligned bases
  Node* begin = AddSequence(sequence, weights, 0, valid.front());
  Node* prev = begin ? nodes_.back().get() : nullptr;
  Node* last = AddSequence(sequence, weights, valid.back() + 1, sequence_len);

  // add aligned bases
  for (const auto& it : alignment) {
    if (it.second == -1) {
      continue;
    }

    std::uint32_t code = coder_[sequence[it.second]];
    Node* curr = nullptr;
    if (it.first == -1) {
      curr = AddNode(code);
    } else {
      auto jt = nodes_[it.first].get();
      if (jt->code == code) {
        curr = jt;
      } else {
        for (const auto& kt : jt->aligned_nodes) {
          if (kt->code == code) {
            curr = kt;
            break;
          }
        }
        if (!curr) {
          curr = AddNode(code);
          for (const auto& kt : jt->aligned_nodes) {
            kt->aligned_nodes.emplace_back(curr);
            curr->aligned_nodes.emplace_back(kt);
          }
          jt->aligned_nodes.emplace_back(curr);
          curr->aligned_nodes.emplace_back(jt);
        }
      }
    }
    if (!begin) {
      begin = curr;
    }
    if (prev) {  // both nodes contribute to weight
      AddEdge(prev, curr, weights[it.second - 1] + weights[it.second]);
    }
    prev = curr;
  }
  if (last) {
    AddEdge(prev, last, weights[valid.back()] + weights[valid.back() + 1]);
  }
  sequences_.emplace_back(begin);

  TopologicalSort();
}

void Graph::TopologicalSort() {
  rank_to_node_.clear();

  std::vector<std::uint8_t> marks(nodes_.size(), 0);
  std::vector<bool> ignored(nodes_.size(), 0);

  std::stack<Node*> stack;
  for (const auto& it : nodes_) {
    if (marks[it->id] != 0) {
      continue;
    }
    stack.push(it.get());
    while (!stack.empty()) {
      auto curr = stack.top();
      bool is_valid = true;
      if (marks[curr->id] != 2) {
        for (const auto& jt : curr->inedges) {
          if (marks[jt->tail->id] != 2) {
            stack.push(jt->tail);
            is_valid = false;
          }
        }
        if (!ignored[curr->id]) {
          for (const auto& jt : curr->aligned_nodes) {
            if (marks[jt->id] != 2) {
              stack.push(jt);
              ignored[jt->id] = true;
              is_valid = false;
            }
          }
        }

        assert((is_valid || marks[curr->id] != 1) && "Graph is not a DAG");

        if (is_valid) {
          marks[curr->id] = 2;
          if (!ignored[curr->id]) {
            rank_to_node_.emplace_back(curr);
            for (const auto& jt : curr->aligned_nodes) {
              rank_to_node_.emplace_back(jt);
            }
          }
        } else {
          marks[curr->id] = 1;
        }
      }

      if (is_valid) {
        stack.pop();
      }
    }
  }

  assert(IsTopologicallySorted() && "Graph is not topologically sorted");
}

bool Graph::IsTopologicallySorted() const {
  assert(nodes_.size() == rank_to_node_.size() && "Topological sort not called ");  // NOLINT

  std::vector<bool> visited(nodes_.size(), 0);
  for (const auto& it : rank_to_node_) {
    for (const auto& jt : it->inedges) {
      if (!visited[jt->tail->id]) {
        return false;
      }
    }
    visited[it->id] = 1;
  }

  return true;
}

std::vector<std::uint32_t> Graph::InitializeMultipleSequenceAlignment(
    std::uint32_t* row_size) const {
  std::vector<std::uint32_t> dst(nodes_.size());
  std::uint32_t j = 0;
  for (std::uint32_t i = 0; i < rank_to_node_.size(); ++i, ++j) {
    auto it = rank_to_node_[i];
    dst[it->id] = j;
    for (const auto& jt : it->aligned_nodes) {
      dst[jt->id] = j;
      ++i;
    }
  }
  if (row_size) {
    *row_size = j;
  }
  return dst;
}

std::vector<std::string> Graph::GenerateMultipleSequenceAlignment(
    bool include_consensus) {
  std::uint32_t row_size = 0;
  auto node_id_to_column = InitializeMultipleSequenceAlignment(&row_size);

  std::vector<std::string> dst;
  for (std::uint32_t i = 0; i < sequences_.size(); ++i) {
    std::string row(row_size, '-');
    auto it = sequences_[i];
    while (true) {
      row[node_id_to_column[it->id]] = decoder_[it->code];
      if (!(it = it->Successor(i))) {
        break;
      }
    }
    dst.emplace_back(row);
  }
  if (include_consensus) {
    TraverseHeaviestBundle();
    std::string row(row_size, '-');
    for (const auto& it : consensus_) {
      row[node_id_to_column[it->id]] = decoder_[it->code];
    }
    dst.emplace_back(row);
  }

  return dst;
}

std::string Graph::GenerateConsensus() {
  TraverseHeaviestBundle();
  std::string dst{};
  for (const auto& it : consensus_) {
    dst += decoder_[it->code];
  }
  return dst;
}

std::string Graph::GenerateConsensus(
    std::vector<std::uint32_t>* summary,
    bool verbose) {
  if (!summary) {
    throw std::invalid_argument(
        "[spoa::Graph::GenerateConsensus] error: invalid ptr to summary");
  }

  auto dst = GenerateConsensus();

  summary->clear();
  if (!verbose) {
    for (const auto& it : consensus_) {
      summary->emplace_back(0);
      summary->back() += it->Coverage();
      for (const auto& jt : it->aligned_nodes) {
        summary->back() += jt->Coverage();
      }
    }
  } else {
    summary->resize((num_codes_ + 1) * consensus_.size(), 0);
    auto node_id_to_column = InitializeMultipleSequenceAlignment();

    for (std::uint32_t i = 0; i < sequences_.size(); ++i) {
      Node* it = sequences_[i];
      std::uint32_t c = 0, p, column = node_id_to_column[it->id];
      bool is_gap = false;
      while (true) {
        for (; c < consensus_.size(); ++c) {
          if (node_id_to_column[consensus_[c]->id] < column) {
            continue;
          } else {
            if (node_id_to_column[consensus_[c]->id] == column) {
              if (is_gap) {
                for (std::uint32_t j = p + 1; j < c; ++j) {
                  ++(*summary)[num_codes_ * consensus_.size() + j];
                }
              }
              is_gap = true;
              p = c;
              ++(*summary)[it->code * consensus_.size() + c];
            }
            break;
          }
        }
        if (c == consensus_.size() || !(it = it->Successor(i))) {
          break;
        }
        column = node_id_to_column[it->id];
      }
    }
  }

  return dst;
}

void Graph::TraverseHeaviestBundle() {
  if (rank_to_node_.empty()) {
    return;
  }

  std::vector<Node*> predecessors(nodes_.size(), nullptr);
  std::vector<std::int64_t> scores(nodes_.size(), -1);
  Node* max = nullptr;

  for (const auto& it : rank_to_node_) {
    for (const auto& jt : it->inedges) {
      if ((scores[it->id] < jt->weight) ||
          (scores[it->id] == jt->weight && scores[predecessors[it->id]->id] <= scores[jt->tail->id])) {  // NOLINT
        scores[it->id] = jt->weight;
        predecessors[it->id] = jt->tail;
      }
    }
    if (predecessors[it->id]) {
      scores[it->id] += scores[predecessors[it->id]->id];
    }
    if (!max || scores[max->id] < scores[it->id]) {
      max = it;
    }
  }

  if (!max->outedges.empty()) {
    std::vector<std::uint32_t> node_id_to_rank(nodes_.size(), 0);
    for (std::uint32_t i = 0; i < rank_to_node_.size(); ++i) {
      node_id_to_rank[rank_to_node_[i]->id] = i;
    }
    while (!max->outedges.empty()) {
      max = BranchCompletion(node_id_to_rank[max->id], &scores, &predecessors);
    }
  }

  // traceback
  consensus_.clear();
  while (predecessors[max->id]) {
    consensus_.emplace_back(max);
    max = predecessors[max->id];
  }
  consensus_.emplace_back(max);
  std::reverse(consensus_.begin(), consensus_.end());
}

Graph::Node* Graph::BranchCompletion(
    std::uint32_t rank,
    std::vector<std::int64_t>* scores,
    std::vector<Node*>* predecessors) {
  auto start = rank_to_node_[rank];
  for (const auto& it : start->outedges) {
    for (const auto& jt : it->head->inedges) {
      if (jt->tail != start) {
        (*scores)[jt->tail->id] = -1;
      }
    }
  }

  Node* max = nullptr;
  for (std::uint32_t i = rank + 1; i < rank_to_node_.size(); ++i) {
    auto it = rank_to_node_[i];
    (*scores)[it->id] = -1;
    (*predecessors)[it->id] = nullptr;

    for (const auto& jt : it->inedges) {
      if ((*scores)[jt->tail->id] == -1) {
        continue;
      }
      if (((*scores)[it->id] < jt->weight) ||
          ((*scores)[it->id] == jt->weight && (*scores)[(*predecessors)[it->id]->id] <= (*scores)[jt->tail->id])) {  // NOLINT
        (*scores)[it->id] = jt->weight;
        (*predecessors)[it->id] = jt->tail;
      }
    }
    if ((*predecessors)[it->id]) {
      (*scores)[it->id] += (*scores)[(*predecessors)[it->id]->id];
    }
    if (!max || (*scores)[max->id] < (*scores)[it->id]) {
      max = it;
    }
  }

  return max;
}

std::vector<bool> Graph::ExtractSubgraph(const Node* begin, const Node* end) const {  // NOLINT
  std::vector<bool> dst(nodes_.size(), false);
  std::stack<const Node*> stack;
  stack.push(begin);

  while (!stack.empty()) {
    auto curr = stack.top();
    stack.pop();

    if (!dst[curr->id] && curr->id >= end->id) {
      for (const auto& it : curr->inedges) {
        stack.push(it->tail);
      }
      for (const auto& it : curr->aligned_nodes) {
        stack.push(it);
      }
      dst[curr->id] = true;
    }
  }

  return dst;
}

Graph Graph::Subgraph(
    std::uint32_t begin,
    std::uint32_t end,
    std::vector<const Node*>* subgraph_to_graph) const {
  if (!subgraph_to_graph) {
    throw std::invalid_argument(
        "[spoa::Graph::Subgraph] error: invalid ptr to subgraph_to_graph");
  }

  auto is_in_subgraph = ExtractSubgraph(nodes_[end].get(), nodes_[begin].get());

  // init subgraph
  Graph subgraph{};
  subgraph.num_codes_ = num_codes_;
  subgraph.coder_ = coder_;
  subgraph.decoder_ = decoder_;
  // subgraph.sequences_ = TODO(rvaser) maybe add sequences

  // create a map from subgraph nodes to graph nodes and vice versa
  subgraph_to_graph->clear();
  subgraph_to_graph->resize(nodes_.size(), nullptr);

  std::vector<Node*> graph_to_subgraph(nodes_.size(), nullptr);

  for (const auto& it : nodes_) {
    if (!is_in_subgraph[it->id]) {
      continue;
    }
    subgraph.AddNode(it->code);
    graph_to_subgraph[it->id] = subgraph.nodes_.back().get();
    (*subgraph_to_graph)[subgraph.nodes_.back()->id] = it.get();
  }

  // connect nodes
  for (const auto& it : nodes_) {
    if (!is_in_subgraph[it->id]) {
      continue;
    }
    auto jt = graph_to_subgraph[it->id];
    for (const auto& kt : it->inedges) {
      if (graph_to_subgraph[kt->tail->id]) {
        subgraph.AddEdge(graph_to_subgraph[kt->tail->id], jt, kt->weight);
      }
    }
    for (const auto& kt : it->aligned_nodes) {
      if (graph_to_subgraph[kt->id]) {
        jt->aligned_nodes.emplace_back(graph_to_subgraph[kt->id]);
      }
    }
  }

  subgraph.TopologicalSort();

  return subgraph;
}

void Graph::UpdateAlignment(
    const std::vector<const Node*>& subgraph_to_graph,
    Alignment* alignment) const {
  for (auto& it : *alignment) {
    if (it.first != -1) {
      it.first = subgraph_to_graph[it.first]->id;
    }
  }
}

void Graph::PrintDot(const std::string& path) const {
  if (path.empty()) {
    return;
  }
  std::ofstream os(path);

  std::vector<std::int32_t> consensus_rank(nodes_.size(), -1);
  std::int32_t rank = 0;
  for (const auto& it : consensus_) {
    consensus_rank[it->id] = rank++;
  }

  os << "digraph " << sequences_.size() << " {" << std::endl
     << "  graph [rankdir = LR]" << std::endl;
  for (const auto& it : nodes_) {
    os << "  " << it->id << "[label = \"" << it->id << " - "
       << static_cast<char>(decoder_[it->code]) << "\"";
    if (consensus_rank[it->id] != -1) {
      os << ", style = filled, fillcolor = goldenrod1";
    }
    os << "]" << std::endl;

    for (const auto& jt : it->outedges) {
      os << "  " << it->id << " -> " << jt->head->id
         << " [label = \"" << jt->weight << "\"";
      if (consensus_rank[it->id] + 1 == consensus_rank[jt->head->id]) {
        os << ", color = goldenrod1";
      }
      os << "]" << std::endl;
    }
    for (const auto& jt : it->aligned_nodes) {
      if (jt->id > it->id) {
        os << "  " << it->id << " -> " << jt->id
           << " [style = dotted, arrowhead = none]" << std::endl;
      }
    }
  }
  os << "}" << std::endl;

  os.close();
}

void Graph::Clear() {
  num_codes_ = 0;
  std::fill(coder_.begin(), coder_.end(), -1);
  std::fill(decoder_.begin(), decoder_.end(), -1);
  sequences_.clear();
  nodes_.clear();
  edges_.clear();
  rank_to_node_.clear();
  consensus_.clear();
}

}  // namespace spoa

// BEGIN EXTENSION

#include <cmath>
#include <future>
#include <limits>
#include <type_traits>

namespace spoa {
namespace {

constexpr double kImpossible = -std::numeric_limits<double>::infinity();

double LogSum(double a, double b) {
  if (a < b) std::swap(a, b);
  return b == kImpossible ? a : a + std::log1p(std::exp(b - a));
}

// Sum over gap positions by counting the mismatches on either side.
double SequenceLikelihood(const std::string& reference, const std::string& observed,
                          const Noise& noise) {
  const int size = noise.anchor == 0 ? reference.size() : std::abs(noise.anchor);
  const int start = noise.anchor < 0 ? reference.size() - size : 0;
  const int difference = static_cast<int>(observed.size()) - size;
  if (std::abs(difference) > 1) return kImpossible;
  const double match = 1 - noise.substitution;
  const double mismatch = noise.substitution / 3;
  auto log_bases = [&](int length, int errors) {
    const int matches = length - errors;
    return (matches == 0 ? 0 : matches * std::log(match)) +
        (errors == 0 ? 0 : errors * std::log(mismatch));
  };
  if (difference == 0) {
    int errors = 0;
    for (int i = 0; i < size; ++i) errors += reference[start + i] != observed[i];
    return std::log1p(-noise.gap) + log_bases(size, errors);
  }
  if (noise.gap == 0) return kImpossible;
  const bool insertion = difference > 0;
  const int aligned = size - !insertion;
  std::array<int, 129> histogram{};
  int errors = 0;
  for (int i = 0; i < aligned; ++i) {
    errors += reference[start + i + !insertion] != observed[i + insertion];
  }
  ++histogram[errors];
  for (int i = 0; i < aligned; ++i) {
    errors += (reference[start + i] != observed[i]) -
        (reference[start + i + !insertion] != observed[i + insertion]);
    ++histogram[errors];
  }
  double sum = kImpossible;
  for (int i = 0; i <= aligned; ++i) {
    if (histogram[i]) sum = LogSum(sum, std::log(histogram[i]) + log_bases(aligned, i));
  }
  return sum + std::log(noise.gap) - std::log(2 * (aligned + 1) * (insertion ? 4 : 1));
}

constexpr int kSamples = 4;
constexpr int kFounders = 16;
constexpr int kOrientations = 16;
template<typename Real>
using OrientationVector = std::array<Real, kOrientations>;
using Orientations = OrientationVector<double>;
using PhaseFlips = std::array<double, kSamples>;
using SamplePairs = std::array<int, kSamples>;
using LocalTable = std::array<std::array<Pair, 64>, kSamples>;
using Genotypes = std::array<double, 3>;

int First(int pair) { return pair & 1; }
int Second(int pair) { return pair >> 1; }
int Dose(int pair) { return First(pair) + Second(pair); }
int Phase(int pair) { return First(pair) - Second(pair); }

SamplePairs Chromosomes(int founder, int transmission) {
  return {founder & 3, founder >> 2,
      (founder & 1) | ((founder >> 1) & 2),
      ((founder >> (transmission & 1)) & 1) |
      ((founder >> (1 + (transmission >> 1))) & 2)};
}

struct Assays {
  std::vector<LocalTable> likelihood;
  std::vector<int> span;
  std::vector<PhaseFlips> flip;
  std::vector<Orientations> prior;
};

Assays MakeAssays(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = freq.size();
  const auto& panel = reads.front().panel;
  Assays assays;
  assays.likelihood.resize(n);
  assays.span.resize(n);
  assays.flip.resize(n);
  assays.prior.resize(n);
  for (int i = 0; i < n; ++i) {
    for (int x = 0; x < kFounders; ++x) {
      double weight = 1;
      for (int h = 0; h < 4; ++h) {
        weight *= std::max(1e-60, (x >> h) & 1 ? freq[i] : 1 - freq[i]);
      }
      assays.prior[i][x] = weight;
    }
    const auto& site = panel[i];
    for (int s = 0; s < kSamples; ++s) {
      const auto& depth = site.sample[s];
      assays.flip[i][s] = depth.flip;
      Pair by_pair[4];
      for (int pair = 0; pair < 4; ++pair) {
        const double left = 1 + site.change * First(pair);
        const double right = 1 + site.change * Second(pair);
        const double means[] = {
          0.15 + depth.exposure * ((1 - site.leakage) * left + site.leakage * right),
          0.15 + depth.exposure * ((1 - site.leakage) * right + site.leakage * left)};
        for (int z = 0; z < 2; ++z) {
          by_pair[pair][z] = depth.count[0] * std::log(means[z]) - means[z] +
              depth.count[1] * std::log(means[1 - z]) - means[1 - z];
        }
      }
      for (int j = 0; j < 64; ++j) assays.likelihood[i][s][j] = by_pair[j & 3];
    }
  }

  for (const auto& read : reads) {
    const int size = read.sites.size();
    const int last = read.sites.back();
    const int span = last - read.sites.front();
    assays.span[last] = std::max(assays.span[last], span);
    auto& table = assays.likelihood[last][read.sample];
    Pair factors[64];
    for (int code = 0; code < (1 << (2 * size)); ++code) {
      double retention[2] = {1, 1};
      double support[2] = {1, 1};
      double split_support = 1;
      Pair last_split{};
      for (int j = 0; j < size; ++j) {
        const int pair = (code >> (2 * (size - 1 - j))) & 3;
        const auto& evidence = read.evidence[j];
        const double ratio = panel[read.sites[j]].retention;
        const double r0 = First(pair) ? ratio : 1;
        const double r1 = Second(pair) ? ratio : 1;
        const double e0 = evidence[First(pair)];
        const double e1 = evidence[Second(pair)];
        retention[0] *= r0;
        retention[1] *= r1;
        support[0] *= e0;
        support[1] *= e1;
        if (j + 1 < size) {
          split_support *= (r0 * e0 + r1 * e1) / (r0 + r1);
        } else {
          last_split = {r0 * e0 / (r0 + r1), r1 * e1 / (r0 + r1)};
        }
      }
      Pair origin;
      for (int h = 0; h < 2; ++h) {
        origin[h] = (1 - read.split) * retention[h] * support[h] /
            (retention[0] + retention[1]) + read.split * split_support * last_split[h];
      }
      for (int z = 0; z < 2; ++z) {
        const int tagged = read.tag ^ z;
        factors[code][z] = std::log(std::max(1e-38,
            (1 - read.tag_error) * origin[tagged] + read.tag_error * origin[1 - tagged]));
      }
    }
    for (int j = 0; j < 64; ++j) {
      int code = 0;
      for (int site : read.sites) code = (code << 2) | ((j >> (2 * (last - site))) & 3);
      for (int z = 0; z < 2; ++z) table[j][z] += factors[code][z];
    }
  }

  for (int i = 0; i < n; ++i) {
    for (auto& table : assays.likelihood[i]) {
      const int size = 1 << (2 * (1 + assays.span[i]));
      double maximum = kImpossible;
      for (int j = 0; j < size; ++j) maximum = std::max({maximum, table[j][0], table[j][1]});
      for (int j = 0; j < size; ++j) {
        for (double& value : table[j]) value = std::exp(std::max(-90.0, value - maximum));
      }
    }
  }
  return assays;
}

template<int Stride, typename Real>
void SwitchBit(OrientationVector<Real>& values, Real flip) {
  const Real stay = 1 - flip;
  for (int base = 0; base < kOrientations; base += 2 * Stride) {
    for (int j = base; j < base + Stride; ++j) {
      const Real a = values[j];
      const Real b = values[j + Stride];
      values[j] = stay * a + flip * b;
      values[j + Stride] = flip * a + stay * b;
    }
  }
}

template<typename Real>
OrientationVector<Real> Switch(OrientationVector<Real> values, const PhaseFlips& flip) {
  SwitchBit<1>(values, static_cast<Real>(flip[0]));
  SwitchBit<2>(values, static_cast<Real>(flip[1]));
  SwitchBit<4>(values, static_cast<Real>(flip[2]));
  SwitchBit<8>(values, static_cast<Real>(flip[3]));
  return values;
}

template<typename Real>
void AddProduct(OrientationVector<Real>& to, const OrientationVector<Real>& from,
                const OrientationVector<Real>& weight) {
  for (int z = 0; z < kOrientations; ++z) to[z] += from[z] * weight[z];
}

template<typename Real>
Real Dot(const OrientationVector<Real>& a, const OrientationVector<Real>& b) {
  Real sum = 0;
  for (int z = 0; z < kOrientations; ++z) sum += a[z] * b[z];
  return sum;
}

struct SiteStates {
  // A state remembers the current founder alleles, and also the preceding
  // alleles when a molecule ending at the next site can use them.
  std::vector<Orientations> forward, backward;
  std::vector<Orientations> emission;
  std::vector<OrientationVector<float>> pair_emission, pair_backward;
  std::vector<unsigned> edges;
  std::vector<unsigned> sources;
  unsigned sources_count = 0;
  bool keep_previous = false;
  double scale = 0;

  unsigned Destination(unsigned edge) const {
    return edge & (keep_previous ? 255 : 15);
  }
};

struct Moments {
  // Joint heterozygosity and the signed same/opposite phase contrast.
  double heterozygous = 0;
  double phase = 0;
};

struct Posterior {
  explicit Posterior(int n) : genotype(n * kSamples), phase(n * n * kSamples) {}
  std::vector<Genotypes> genotype;
  std::vector<Moments> phase;
};

class FamilyChain {
 public:
  explicit FamilyChain(const Assays& assays)
      : assays_(assays), sites_(assays.span.size()) {}

  double Forward(int transmission) {
    for (int x = 0; x < kFounders; ++x) pairs_[x] = Chromosomes(x, transmission);
    double log_weight = 0;
    for (unsigned i = 0; i < sites_.size(); ++i) {
      auto& site = sites_[i];
      site.keep_previous = i + 1 < sites_.size() && assays_.span[i + 1] == 2;
      site.forward.assign(site.keep_previous ? 256 : 16, Orientations{});
      const int span = assays_.span[i];
      site.sources_count = span == 0 ? 1 : span == 1 ? 16 : 256;
      site.emission.resize(site.sources_count * kFounders);

      for (unsigned edge = 0; edge < site.emission.size(); ++edge) {
        const int x = edge & 15;
        const int recent = (edge >> 4) & 15;
        const int older = edge >> 8;
        Pair factors[kSamples];
        for (int s = 0; s < kSamples; ++s) {
          const int code = pairs_[x][s] | (span == 0 ? 0 : pairs_[recent][s] << 2) |
              (span < 2 ? 0 : pairs_[older][s] << 4);
          factors[s] = assays_.likelihood[i][s][code];
        }
        auto& likelihood = site.emission[edge];
        for (int z = 0; z < kOrientations; ++z) {
          likelihood[z] = assays_.prior[i][x] * factors[0][z & 1] *
              factors[1][(z >> 1) & 1] * factors[2][(z >> 2) & 1] * factors[3][z >> 3];
        }
      }

      Orientations initial;
      initial.fill(1.0 / kOrientations);
      const auto* previous = i == 0 ? &initial : sites_[i - 1].forward.data();
      const unsigned previous_size = i == 0 ? 1 : sites_[i - 1].forward.size();
      for (unsigned p = 0; p < previous_size; ++p) {
        const auto switched = Switch(previous[p], assays_.flip[i]);
        for (int x = 0; x < kFounders; ++x) {
          const unsigned edge = p * kFounders + x;
          AddProduct(site.forward[site.Destination(edge)], switched,
              site.emission[EmissionIndex(site, edge)]);
        }
      }
      double sum = 0;
      for (const auto& state : site.forward) for (double value : state) sum += value;
      if (!(sum > 0) || !std::isfinite(sum)) return kImpossible;
      site.scale = 1 / sum;
      log_weight += std::log(sum);
      for (auto& state : site.forward) for (double& value : state) value *= site.scale;
    }
    return log_weight;
  }

  Posterior Marginals() {
    const int n = sites_.size();
    Posterior result(n);
    sites_.back().backward.resize(sites_.back().forward.size());
    for (auto& state : sites_.back().backward) state.fill(1);

    for (int i = n - 1; i >= 0; --i) {
      auto& site = sites_[i];
      for (unsigned state = 0; state < site.forward.size(); ++state) {
        const double mass = Dot(site.forward[state], site.backward[state]);
        for (int s = 0; s < kSamples; ++s) {
          result.genotype[s * n + i][Dose(pairs_[state & 15][s])] += mass;
        }
      }
      if (i == 0) break;

      auto& previous = sites_[i - 1];
      site.edges.clear();
      site.sources.clear();
      previous.backward.resize(previous.forward.size());
      for (auto& likelihood : site.emission) for (double& weight : likelihood) {
        weight *= site.scale;
      }
      for (unsigned p = 0; p < previous.forward.size(); ++p) {
        Orientations accum{};
        const auto switched = Switch(previous.forward[p], assays_.flip[i]);
        unsigned before = site.edges.size();
        for (int x = 0; x < kFounders; ++x) {
          const unsigned edge = p * kFounders + x;
          const auto& next = site.backward[site.Destination(edge)];
          const auto& weights = site.emission[EmissionIndex(site, edge)];
          AddProduct(accum, next, weights);

          // The omitted edge mass bounds the absolute error in the pair moments.
          double mass = 0;
          for (int z = 0; z < kOrientations; ++z) mass += switched[z] * weights[z] * next[z];
          const double cutoff = n <= 6 ? 1e-12 : 4e-8;
          if (mass > cutoff) site.edges.push_back(edge);
        }
        if (site.edges.size() != before) site.sources.push_back(p);
        previous.backward[p] = Switch(accum, assays_.flip[i]);
      }
    }

    // Pair messages are bounded by the forward messages. When the adjoint
    // and the rescaled emissions are moderate, single precision suffices
    // for this pass and allows wider SIMD operations.
    const bool use_float = n > 6 && PreparePairTables();
    for (int s = 0; s < kSamples; ++s) {
      for (int first = 0; first < n - 1; ++first) {
        if (result.genotype[s * n + first][1] <= 1e-10) continue;
        if (use_float) {
          PairMoments<float>(s, first, result);
        } else {
          PairMoments<double>(s, first, result);
        }
      }
    }
    return result;
  }

 private:
  static unsigned EmissionIndex(const SiteStates& site, unsigned edge) {
    return edge & (site.sources_count * kFounders - 1);
  }

  bool PreparePairTables() {
    for (unsigned i = 1; i < sites_.size(); ++i) {
      auto& site = sites_[i];
      site.pair_emission.resize(site.emission.size());
      site.pair_backward.resize(site.backward.size());
      for (unsigned edge : site.edges) {
        const unsigned j = EmissionIndex(site, edge);
        for (int z = 0; z < kOrientations; ++z) {
          const double weight = site.emission[j][z];
          if (weight > 1e12) return false;
          site.pair_emission[j][z] = weight;
        }
      }
      for (unsigned j = 0; j < site.backward.size(); ++j) {
        for (int z = 0; z < kOrientations; ++z) {
          const double weight = site.backward[j][z];
          if (weight > 1e12) return false;
          site.pair_backward[j][z] = weight;
        }
      }
    }
    return true;
  }

  template<typename Real>
  void PairMoments(int sample, int first, Posterior& result) const {
    const int n = sites_.size();
    // Propagate two disjoint events: the initial alternate was on chromosome
    // zero or on chromosome one. This also gives the conditioning denominator.
    struct Events {
      std::array<OrientationVector<Real>, 2> origin;
    };
    std::array<Events, 256> buffers[2]{};
    auto* current = buffers[0].data();
    auto* next = buffers[1].data();
    const auto& start = sites_[first];
    for (unsigned state = 0; state < start.forward.size(); ++state) {
      const int pair = pairs_[state & 15][sample];
      if (Phase(pair)) {
        for (int z = 0; z < kOrientations; ++z) {
          current[state].origin[Second(pair)][z] = start.forward[state][z];
        }
      }
    }

    for (int i = first + 1; i < n; ++i) {
      const auto& site = sites_[i];
      std::fill_n(next, site.forward.size(), Events{});
      const auto& emission = [&]() -> const std::vector<OrientationVector<Real>>& {
        if constexpr (std::is_same_v<Real, float>) return site.pair_emission;
        else return site.emission;
      }();
      const auto& adjoint = [&]() -> const std::vector<OrientationVector<Real>>& {
        if constexpr (std::is_same_v<Real, float>) return site.pair_backward;
        else return site.backward;
      }();
      auto edge_it = site.edges.begin();
      for (unsigned source : site.sources) {
        const auto left = Switch(current[source].origin[0], assays_.flip[i]);
        const auto right = Switch(current[source].origin[1], assays_.flip[i]);
        while (edge_it != site.edges.end() && *edge_it / kFounders == source) {
          const unsigned edge = *edge_it++;
          auto& destination = next[site.Destination(edge)];
          const auto& weights = emission[EmissionIndex(site, edge)];
          AddProduct(destination.origin[0], left, weights);
          AddProduct(destination.origin[1], right, weights);
        }
      }
      auto& out = result.phase[(sample * n + first) * n + i];
      for (unsigned state = 0; state < site.forward.size(); ++state) {
        const int pair = pairs_[state & 15][sample];
        if (!Phase(pair)) continue;
        const auto& backward = adjoint[state];
        const double cis = Dot(next[state].origin[Second(pair)], backward);
        const double trans = Dot(next[state].origin[First(pair)], backward);
        out.heterozygous += cis + trans;
        out.phase += cis - trans;
      }
      std::swap(current, next);
    }
  }

  const Assays& assays_;
  std::vector<SiteStates> sites_;
  std::array<SamplePairs, kFounders> pairs_;
};

void Merge(Posterior& into, const Posterior& other, double a, double b) {
  for (unsigned j = 0; j < into.genotype.size(); ++j) {
    for (int d = 0; d < 3; ++d) {
      into.genotype[j][d] = a * into.genotype[j][d] + b * other.genotype[j][d];
    }
  }
  for (unsigned j = 0; j < into.phase.size(); ++j) {
    auto& moment = into.phase[j];
    moment.heterozygous = a * moment.heterozygous + b * other.phase[j].heterozygous;
    moment.phase = a * moment.phase + b * other.phase[j].phase;
  }
}

double Infer(const Assays& assays, int begin, int end, Posterior& posterior) {
  FamilyChain chain(assays);
  double total = kImpossible;
  for (int transmission = begin; transmission < end; ++transmission) {
    const double weight = chain.Forward(transmission);
    if (weight == kImpossible || weight < total - 24) continue;
    auto conditional = chain.Marginals();
    const double merged = LogSum(total, weight);
    const double a = std::exp(total - merged);
    const double b = std::exp(weight - merged);
    Merge(posterior, conditional, a, b);
    total = merged;
  }
  return total;
}

bool IsUsable(const Posterior& posterior) {
  for (const auto& g : posterior.genotype) {
    if (!(std::abs(g[0] + g[1] + g[2] - 1) < 1e-6)) return false;
  }
  for (const auto& p : posterior.phase) {
    if (!std::isfinite(p.phase) || !std::isfinite(p.heterozygous)) return false;
  }
  return true;
}

void RefinePhase(const Posterior& posterior, int transmission, std::vector<int>& founders) {
  const int n = founders.size();
  std::array<SamplePairs, kFounders> pairs;
  for (int x = 0; x < kFounders; ++x) pairs[x] = Chromosomes(x, transmission);

  // With the genotypes fixed, the squared phase agreement of a call is
  // determined by the pair moments. Improve this agreement jointly for
  // the four samples over founder assignments with the same dosage.
  for (int sweep = 0; sweep < 4; ++sweep) {
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      std::array<double, kSamples> agreement{};
      std::array<int, kSamples> dosage{};
      for (int s = 0; s < kSamples; ++s) {
        dosage[s] = Dose(pairs[founders[i]][s]);
        if (dosage[s] != 1) continue;
        for (int j = 0; j < n; ++j) {
          if (j == i) continue;
          const auto& moment = posterior.phase[(s * n + std::min(i, j)) * n + std::max(i, j)];
          agreement[s] += moment.phase * Phase(pairs[founders[j]][s]);
        }
      }
      auto score = [&](int x) {
        double value = 0;
        for (int s = 0; s < kSamples; ++s) {
          if (Dose(pairs[x][s]) != dosage[s]) return kImpossible;
          value += agreement[s] * Phase(pairs[x][s]);
        }
        return value;
      };
      int best = founders[i];
      double maximum = score(best);
      for (int x = 0; x < kFounders; ++x) {
        const double value = score(x);
        if (value > maximum + 1e-12) {
          best = x;
          maximum = value;
        }
      }
      changed |= best != founders[i];
      founders[i] = best;
    }
    if (!changed) break;
  }
}

void Decode(const Posterior& posterior, int n, Calls& calls) {
  std::vector<double> signed_phase(n * kSamples);
  for (int s = 0; s < kSamples; ++s) {
    auto moment = [&](int i, int j) {
      if (i == j) return posterior.genotype[s * n + i][1];
      return posterior.phase[(s * n + std::min(i, j)) * n + std::max(i, j)].phase;
    };
    int pivot = 0;
    double best = -1;
    for (int i = 0; i < n; ++i) {
      double total = 0;
      for (int j = 0; j < n; ++j) total += std::abs(moment(i, j));
      if (total > best) {
        best = total;
        pivot = i;
      }
    }
    for (int i = 0; i < n; ++i) signed_phase[s * n + i] = moment(pivot, i);
  }

  // Align each sample to an inferred phase at its pivot, then minimize an
  // additive genotype and path loss over Mendelian calls.
  double best = kImpossible;
  std::vector<int> founders(n), candidate(n);
  int choice = 0;
  for (int transmission = 0; transmission < 4; ++transmission) {
    std::array<SamplePairs, kFounders> pairs;
    for (int x = 0; x < kFounders; ++x) pairs[x] = Chromosomes(x, transmission);
    for (int orientation = 0; orientation < kOrientations; ++orientation) {
      double total = 0;
      for (int i = 0; i < n; ++i) {
        double utility[kSamples][4];
        for (int s = 0; s < kSamples; ++s) {
          const auto& g = posterior.genotype[s * n + i];
          const double mean = g[1] + 2 * g[2];
          const double phase = signed_phase[s * n + i] * ((orientation >> s) & 1 ? -1 : 1);
          utility[s][0] = g[0] - 0.55 * mean;
          utility[s][1] = g[1] - 0.55 * (1 - phase);
          utility[s][2] = g[1] - 0.55 * (1 + phase);
          utility[s][3] = g[2] - 0.55 * (2 - mean);
        }
        double site_best = kImpossible;
        for (int x = 0; x < kFounders; ++x) {
          double score = 0;
          for (int s = 0; s < kSamples; ++s) score += utility[s][pairs[x][s]];
          if (score > site_best) {
            site_best = score;
            candidate[i] = x;
          }
        }
        total += site_best;
      }
      if (total > best) {
        best = total;
        founders = candidate;
        choice = transmission;
      }
    }
  }
  RefinePhase(posterior, choice, founders);
  calls.paternal = choice & 1;
  calls.maternal = choice >> 1;
  for (int h = 0; h < 4; ++h) {
    calls.paths[h].resize(n);
    for (int i = 0; i < n; ++i) calls.paths[h][i] = '0' + ((founders[i] >> h) & 1);
  }
}

}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  auto sequence = [&](unsigned label) {
    std::string bases;
    for (auto* node = sequences_[label]; node; node = node->Successor(label)) {
      bases.push_back(static_cast<char>(decoder_[node->code]));
    }
    return bases;
  };
  const std::array<std::string, 2> templates{sequence(0), sequence(1)};
  std::vector<Pair> evidence;
  evidence.reserve(noise.size());
  for (unsigned i = 0; i < noise.size(); ++i) {
    const auto observed = sequence(i + 2);
    const double log0 = SequenceLikelihood(templates[0], observed, noise[i]);
    const double log1 = SequenceLikelihood(templates[1], observed, noise[i]);
    const double maximum = std::max(log0, log1);
    if (maximum == kImpossible) {
      evidence.push_back({0.5, 0.5});
      continue;
    }
    const double p0 = std::exp(log0 - maximum);
    const double p1 = std::exp(log1 - maximum);
    const double alias = noise[i].alias;
    evidence.push_back({((1 - alias) * p0 + alias * p1) / (p0 + p1),
        ((1 - alias) * p1 + alias * p0) / (p0 + p1)});
  }
  return evidence;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = freq.size();
  auto assays = MakeAssays(freq, reads);
  Posterior posterior(n);
  const int wide = std::count(assays.span.begin(), assays.span.end(), 2);
  if (n >= 8 && wide >= 4) {
    Posterior other(n);
    auto task = std::async(std::launch::async, [&] { return Infer(assays, 2, 4, other); });
    const double left = Infer(assays, 0, 2, posterior);
    const double right = task.get();
    const double total = LogSum(left, right);
    if (total != kImpossible) {
      Merge(posterior, other, std::exp(left - total), std::exp(right - total));
    }
  } else {
    Infer(assays, 0, 4, posterior);
  }

  // Extreme counts with deterministic phase transitions can take some
  // posterior messages outside binary64's representable range.
  if (!IsUsable(posterior)) {
    for (auto& flips : assays.flip) {
      for (double& flip : flips) flip = std::max(flip, 1e-8);
    }
    for (auto& site : assays.likelihood) {
      for (auto& sample : site) {
        for (auto& entry : sample) {
          for (double& value : entry) value = std::max(value, 1e-18);
        }
      }
    }
    posterior = Posterior(n);
    Infer(assays, 0, 4, posterior);
  }

  Calls calls;
  Decode(posterior, n, calls);
  calls.genotype = std::move(posterior.genotype);
  for (auto& g : calls.genotype) {
    const double sum = g[0] + g[1] + g[2];
    for (double& value : g) value /= sum;
  }
  for (int s = 0; s < kSamples; ++s) {
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        const auto& p = posterior.phase[(s * n + i) * n + j];
        calls.cis.push_back(p.heterozygous > 0 ?
            std::clamp(0.5 + 0.5 * p.phase / p.heterozygous, 0.0, 1.0) : 0.5);
      }
    }
  }
  return calls;
}
}  // namespace spoa
