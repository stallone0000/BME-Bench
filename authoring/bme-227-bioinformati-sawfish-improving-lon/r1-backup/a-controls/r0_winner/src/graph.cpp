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
#include <limits>
#include <numeric>
#include <string_view>

namespace spoa {
namespace {

double TemplateLikelihood(std::string_view branch, const std::string& bases,
    const Noise& noise) {
  if (noise.anchor > 0) {
    branch = branch.substr(0, noise.anchor);
  } else if (noise.anchor < 0) {
    branch.remove_prefix(branch.size() - static_cast<std::size_t>(-noise.anchor));
  }

  const int length = branch.size();
  const int observed = bases.size();
  const double match = 1.0 - noise.substitution;
  const double mismatch = noise.substitution / 3.0;
  const auto emission = [&](char expected, char actual) {
    return expected == actual ? match : mismatch;
  };

  if (observed == length) {
    double probability = 1.0 - noise.gap;
    for (int i = 0; i < length; ++i) {
      probability *= emission(branch[i], bases[i]);
    }
    return probability;
  }

  // Prefix and suffix products sum over all indel positions in linear time.
  std::array<double, 129> suffix;
  if (observed == length - 1) {
    suffix[observed] = 1.0;
    for (int i = observed - 1; i >= 0; --i) {
      suffix[i] = emission(branch[i + 1], bases[i]) * suffix[i + 1];
    }
    double prefix = 1.0;
    double sum = suffix[0];
    for (int i = 0; i < observed; ++i) {
      prefix *= emission(branch[i], bases[i]);
      sum += prefix * suffix[i + 1];
    }
    return sum * (0.5 * noise.gap / length);
  }
  if (observed == length + 1) {
    suffix[length] = 1.0;
    for (int i = length - 1; i >= 0; --i) {
      suffix[i] = emission(branch[i], bases[i + 1]) * suffix[i + 1];
    }
    double prefix = 1.0;
    double sum = suffix[0];
    for (int i = 0; i < length; ++i) {
      prefix *= emission(branch[i], bases[i]);
      sum += prefix * suffix[i + 1];
    }
    // A uniformly inserted letter remains uniform after substitution.
    return sum * (0.125 * noise.gap / (length + 1));
  }
  return 0.0;
}

constexpr int kStates = 16;
constexpr int kPairs = kStates * kStates;
constexpr int kSamples = 4;
constexpr int kDraws = 512;
using PairWeights = std::array<double, kPairs>;
using StatePaths = std::vector<int>;

struct Transmission {
  int paternal;
  int maternal;

  int Diplotype(int sample, int state) const {
    if (sample < 2) {
      return (state >> (2 * sample)) & 3;
    }
    const int father = sample == 2 ? 0 : paternal;
    const int mother = sample == 2 ? 2 : 2 + maternal;
    return ((state >> father) & 1) | (((state >> mother) & 1) << 1);
  }
};

constexpr int kDosage[4] = {0, 1, 1, 2};
constexpr int kPhase[4] = {0, 1, -1, 0};

struct SiteFactor {
  // Fixing the middle state makes each span-two transition a 16 by 16 matrix.
  std::vector<double> span;
  PairWeights adjacent;
  std::array<double, kStates> single;

  SiteFactor() {
    adjacent.fill(1.0);
    single.fill(1.0);
  }

  const double* Row(int previous, int oldest) const {
    return (span.empty() ? adjacent.data() + previous * kStates
                         : span.data() + (previous * kStates + oldest) * kStates);
  }
};

struct ReadFactor {
  int sample;
  int first;
  int last;
  std::vector<double> weights;
};

std::vector<ReadFactor> ReadFactors(const std::vector<Fragment>& reads) {
  std::vector<ReadFactor> factors;
  for (const auto& read : reads) {
    std::vector<int> sites;
    std::vector<Pair> evidence;
    for (std::size_t i = 0; i < read.sites.size(); ++i) {
      const auto& pair = read.evidence[i];
      if (pair[0] != pair[1]) {
        sites.push_back(read.sites[i]);
        evidence.push_back(pair);
      }
    }
    if (sites.empty()) {
      continue;
    }
    if (read.split == 1.0 || sites.size() == 1) {
      for (std::size_t j = 0; j < sites.size(); ++j) {
        const auto& p = evidence[j];
        factors.push_back({read.sample, sites[j], sites[j],
            {p[0], 0.5 * (p[0] + p[1]), 0.5 * (p[0] + p[1]), p[1]}});
      }
      continue;
    }

    ReadFactor factor{read.sample, sites.front(), sites.back(), {}};
    factor.weights.resize(1 << (2 * (factor.last - factor.first + 1)));
    for (std::size_t state = 0; state < factor.weights.size(); ++state) {
      double first = 1.0, second = 1.0, independent = 1.0;
      for (std::size_t j = 0; j < sites.size(); ++j) {
        const int dip = (state >> (2 * (sites[j] - factor.first))) & 3;
        const double p = evidence[j][dip & 1];
        const double q = evidence[j][dip >> 1];
        first *= p;
        second *= q;
        independent *= 0.5 * (p + q);
      }
      factor.weights[state] = 0.5 * (1.0 - read.split) * (first + second)
          + read.split * independent;
    }
    factors.push_back(std::move(factor));
  }
  std::vector<ReadFactor> combined;
  std::array<std::array<std::array<int, 3>, 16>, kSamples> indices;
  for (auto& sample : indices) {
    for (auto& site : sample) {
      site.fill(-1);
    }
  }
  for (auto& factor : factors) {
    int& index = indices[factor.sample][factor.last][factor.last - factor.first];
    if (index == -1) {
      index = combined.size();
      combined.push_back(std::move(factor));
    } else {
      auto& weights = combined[index].weights;
      for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] *= factor.weights[i];
      }
    }
  }
  return combined;
}

struct Posterior {
  Transmission transmission;
  std::vector<SiteFactor> factors;
  std::vector<PairWeights> forward;
  std::vector<PairWeights> backward;
  std::vector<double> scales;
  StatePaths mode;
  double log_mass = -std::numeric_limits<double>::infinity();

  Posterior(Transmission t, int n)
      : transmission(t), factors(n), forward(n), backward(n), scales(n), mode(n) {}

  void Infer(const std::vector<double>& freq, const std::vector<ReadFactor>& reads) {
    const int n = freq.size();
    for (int i = 0; i < n; ++i) {
      for (int state = 0; state < kStates; ++state) {
        double prior = 1.0;
        for (int bit = 0; bit < 4; ++bit) {
          prior *= (state & (1 << bit)) ? freq[i] : 1.0 - freq[i];
        }
        factors[i].single[state] = prior;
      }
    }

    for (const auto& read : reads) {
      auto& factor = factors[read.last];
      std::array<int, kStates> dip;
      for (int s = 0; s < kStates; ++s) {
        dip[s] = transmission.Diplotype(read.sample, s);
      }
      switch (read.last - read.first) {
        case 0:
          for (int c = 0; c < kStates; ++c) {
            factor.single[c] *= read.weights[dip[c]];
          }
          break;
        case 1:
          for (int b = 0; b < kStates; ++b) {
            for (int c = 0; c < kStates; ++c) {
              factor.adjacent[b * kStates + c] *= read.weights[dip[b] + 4 * dip[c]];
            }
          }
          break;
        case 2:
          if (factor.span.empty()) {
            factor.span.assign(kPairs * kStates, 1.0);
          }
          for (int b = 0; b < kStates; ++b) {
            for (int a = 0; a < kStates; ++a) {
              auto* row = factor.span.data() + (b * kStates + a) * kStates;
              const int prefix = dip[a] + 4 * dip[b];
              for (int c = 0; c < kStates; ++c) {
                row[c] *= read.weights[prefix + 16 * dip[c]];
              }
            }
          }
          break;
      }
    }

    for (auto& factor : factors) {
      for (int b = 0; b < kStates; ++b) {
        auto* adjacent = factor.adjacent.data() + b * kStates;
        for (int c = 0; c < kStates; ++c) {
          adjacent[c] *= factor.single[c];
        }
        if (!factor.span.empty()) {
          for (int a = 0; a < kStates; ++a) {
            auto* row = factor.span.data() + (b * kStates + a) * kStates;
            for (int c = 0; c < kStates; ++c) {
              row[c] *= adjacent[c];
            }
          }
        }
      }
    }

    PairWeights best{};
    std::vector<std::array<unsigned char, kPairs>> trace(n);
    forward[0].fill(0.0);
    for (int c = 0; c < kStates; ++c) {
      forward[0][c] = factors[0].single[c];
      best[c] = forward[0][c];
    }
    scales[0] = std::accumulate(forward[0].begin(), forward[0].end(), 0.0);
    if (scales[0] == 0.0) {
      return;
    }
    double mass = std::log(scales[0]);
    for (double& weight : forward[0]) {
      weight /= scales[0];
    }

    for (int i = 1; i < n; ++i) {
      PairWeights next_best{};
      const auto& factor = factors[i];
      const int oldest_count = i == 1 ? 1 : kStates;
      if (factor.span.empty()) {
        for (int b = 0; b < kStates; ++b) {
          auto* next = forward[i].data() + b * kStates;
          double sum = 0.0, maximum = -1.0;
          int argmax = 0;
          for (int a = 0; a < oldest_count; ++a) {
            sum += forward[i - 1][a * kStates + b];
            if (best[a * kStates + b] > maximum) {
              maximum = best[a * kStates + b];
              argmax = a;
            }
          }
          const double* row = factor.Row(b, 0);
          for (int c = 0; c < kStates; ++c) {
            next[c] = sum * row[c];
            next_best[b * kStates + c] = maximum * row[c];
            trace[i][b * kStates + c] = argmax;
          }
        }
      } else {
        forward[i].fill(0.0);
        for (int b = 0; b < kStates; ++b) {
          for (int a = 0; a < kStates; ++a) {
            const double* row = factor.Row(b, a);
            const double sum = forward[i - 1][a * kStates + b];
            const double previous_best = best[a * kStates + b];
            for (int c = 0; c < kStates; ++c) {
              const int index = b * kStates + c;
              forward[i][index] += sum * row[c];
              const double candidate = previous_best * row[c];
              if (candidate > next_best[index]) {
                next_best[index] = candidate;
                trace[i][index] = a;
              }
            }
          }
        }
      }
      scales[i] = std::accumulate(forward[i].begin(), forward[i].end(), 0.0);
      if (scales[i] == 0.0) {
        return;
      }
      mass += std::log(scales[i]);
      for (int ab = 0; ab < kPairs; ++ab) {
        forward[i][ab] /= scales[i];
        best[ab] = next_best[ab] / scales[i];
      }
    }

    int pair = std::max_element(best.begin(), best.end()) - best.begin();
    for (int i = n - 1; i >= 1; --i) {
      mode[i] = pair % kStates;
      pair = trace[i][pair] * kStates + pair / kStates;
    }
    mode[0] = pair % kStates;

    backward.back().fill(1.0);
    for (int i = n - 1; i > 0; --i) {
      const auto& factor = factors[i];
      const int oldest_count = factor.span.empty() ? 1 : kStates;
      for (int b = 0; b < kStates; ++b) {
        for (int a = 0; a < oldest_count; ++a) {
          const double* row = factor.Row(b, a);
          double sum = 0.0;
          for (int c = 0; c < kStates; ++c) {
            sum += row[c] * backward[i][b * kStates + c];
          }
          backward[i - 1][a * kStates + b] = sum;
        }
      }
      if (factor.span.empty()) {
        for (int a = 1; a < kStates; ++a) {
          std::copy_n(backward[i - 1].begin(), kStates,
              backward[i - 1].begin() + a * kStates);
        }
      }
      auto& weights = backward[i - 1];
      const double maximum = *std::max_element(weights.begin(), weights.end());
      if (maximum == 0.0) {
        return;
      }
      for (double& weight : weights) {
        weight /= maximum;
      }
      if (std::inner_product(weights.begin(), weights.end(),
              forward[i - 1].begin(), 0.0) == 0.0) {
        return;
      }
    }
    log_mass = mass;
  }
};

using Features = std::array<double, 2 * kSamples>;
using FeatureWeights = std::array<Features, kPairs>;

void AccumulateMarginals(const Posterior& posterior, double weight, Calls& calls,
    std::vector<Pair>& phase) {
  const int n = posterior.forward.size();
  std::array<std::array<int, kSamples>, kStates> diplotypes;
  for (int c = 0; c < kStates; ++c) {
    for (int s = 0; s < kSamples; ++s) {
      diplotypes[c][s] = posterior.transmission.Diplotype(s, c);
    }
  }

  std::vector<double> joint_scales(n);
  for (int i = 0; i < n; ++i) {
    std::array<double, kStates> marginal{};
    for (int ab = 0; ab < kPairs; ++ab) {
      marginal[ab % kStates] += posterior.forward[i][ab] * posterior.backward[i][ab];
    }
    joint_scales[i] = std::accumulate(marginal.begin(), marginal.end(), 0.0);
    for (int c = 0; c < kStates; ++c) {
      const double p = weight * (marginal[c] / joint_scales[i]);
      for (int s = 0; s < kSamples; ++s) {
        calls.genotype[s * n + i][kDosage[diplotypes[c][s]]] += p;
      }
    }
  }

  // Carry the left site's het indicator and signed phase through the same
  // transitions as the forward probabilities. Multiplying by the right site's
  // features gives P(both het) and P(cis and het) - P(trans and het).
  const int pairs = n * (n - 1) / 2;
  int index = 0;
  for (int i = 0; i < n - 1; ++i) {
    FeatureWeights current;
    const int pair_count = i == 0 ? kStates : kPairs;
    for (int ab = 0; ab < pair_count; ++ab) {
      for (int s = 0; s < kSamples; ++s) {
        const int sign = kPhase[diplotypes[ab % kStates][s]];
        const double p = posterior.forward[i][ab];
        current[ab][s] = sign != 0 ? p : 0.0;
        current[ab][kSamples + s] = sign * p;
      }
    }

    FeatureWeights scratch;
    auto* from = &current;
    auto* to = &scratch;
    for (int j = i + 1; j < n; ++j, ++index) {
      const auto& factor = posterior.factors[j];
      std::array<Features, kStates> right{};
      const int oldest_count = j == 1 ? 1 : kStates;
      for (int b = 0; b < kStates; ++b) {
        auto* next = to->data() + b * kStates;
        if (factor.span.empty()) {
          Features sum{};
          for (int a = 0; a < oldest_count; ++a) {
            for (int f = 0; f < 2 * kSamples; ++f) {
              sum[f] += (*from)[a * kStates + b][f];
            }
          }
          const double* row = factor.Row(b, 0);
          for (int c = 0; c < kStates; ++c) {
            for (int f = 0; f < 2 * kSamples; ++f) {
              next[c][f] = row[c] * sum[f];
            }
          }
        } else {
          std::fill_n(next, kStates, Features{});
          for (int a = 0; a < kStates; ++a) {
            const double* row = factor.Row(b, a);
            const auto& start = (*from)[a * kStates + b];
            for (int c = 0; c < kStates; ++c) {
              for (int f = 0; f < 2 * kSamples; ++f) {
                next[c][f] += row[c] * start[f];
              }
            }
          }
        }
        for (int c = 0; c < kStates; ++c) {
          const double beta = posterior.backward[j][b * kStates + c];
          for (int f = 0; f < 2 * kSamples; ++f) {
            next[c][f] /= posterior.scales[j];
            right[c][f] += beta * next[c][f];
          }
        }
      }

      Features totals{};
      for (int c = 0; c < kStates; ++c) {
        for (int s = 0; s < kSamples; ++s) {
          const int sign = kPhase[diplotypes[c][s]];
          totals[s] += sign != 0 ? right[c][s] : 0.0;
          totals[kSamples + s] += sign * right[c][kSamples + s];
        }
      }
      for (int s = 0; s < kSamples; ++s) {
        auto& joint = phase[s * pairs + index];
        joint[0] += weight * (totals[s] / joint_scales[j]);
        joint[1] += weight * (totals[kSamples + s] / joint_scales[j]);
      }
      std::swap(from, to);
    }
  }
}

using Draws = std::array<int, kDraws>;
using SampleDraws = std::array<Draws, kSamples>;

double Uniform(std::uint64_t& seed) {
  seed ^= seed >> 12;
  seed ^= seed << 25;
  seed ^= seed >> 27;
  return ((seed * UINT64_C(2685821657736338717)) >> 11) * 0x1p-53;
}

template <std::size_t Size>
int Select(const std::array<double, Size>& cumulative, double uniform) {
  const double target = uniform * cumulative.back();
  const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), target);
  return it == cumulative.end() ? Size - 1 : it - cumulative.begin();
}

std::vector<SampleDraws> DrawPhase(const std::vector<Posterior>& models,
    const std::array<double, 4>& weights) {
  const int n = models[0].forward.size();
  std::vector<SampleDraws> phase(n);
  std::array<double, 4> transmission_cdf;
  std::partial_sum(weights.begin(), weights.end(), transmission_cdf.begin());

  std::uint64_t seed = 0xc6bc279692b5cc83ULL;
  for (int t = 0; t < 4; ++t) {
    if (weights[t] == 0.0) {
      continue;
    }
    const auto& model = models[t];
    PairWeights final_cdf;
    std::partial_sum(model.forward.back().begin(), model.forward.back().end(),
        final_cdf.begin());
    std::vector<std::array<std::array<double, kStates>, kPairs>> cdf(n);
    for (int i = 2; i < n; ++i) {
      const auto& factor = model.factors[i];
      for (int b = 0; b < kStates; ++b) {
        for (int c = 0; c < kStates; ++c) {
          auto& cumulative = cdf[i][b * kStates + c];
          double sum = 0.0;
          for (int a = 0; a < kStates; ++a) {
            const double previous = model.forward[i - 1][a * kStates + b];
            sum += factor.span.empty() ? previous : previous * factor.Row(b, a)[c];
            cumulative[a] = sum;
          }
        }
      }
    }

    for (int draw = 0; draw < kDraws; ++draw) {
      // Stratify the transmission draw, then draw the path backwards.
      if (Select(transmission_cdf, (draw + 0.5) / kDraws) != t) {
        continue;
      }
      int pair = Select(final_cdf, Uniform(seed));
      for (int i = n - 1; i >= 0; --i) {
        for (int s = 0; s < kSamples; ++s) {
          phase[i][s][draw] = kPhase[model.transmission.Diplotype(s, pair % kStates)];
        }
        if (i >= 2) {
          pair = Select(cdf[i][pair], Uniform(seed)) * kStates + pair / kStates;
        } else {
          pair /= kStates;
        }
      }
    }
  }
  return phase;
}

constexpr double kPathWeight = 0.65;

StatePaths ChoosePaths(const Posterior& model, const Calls& calls,
    const std::vector<SampleDraws>& phase, double& best_loss) {
  const int n = phase.size();
  using DipCosts = std::array<double, 4>;
  std::vector<std::array<DipCosts, kSamples>> costs(n);
  std::array<std::array<int, kSamples>, kStates> diplotypes;
  for (int state = 0; state < kStates; ++state) {
    for (int s = 0; s < kSamples; ++s) {
      diplotypes[state][s] = model.transmission.Diplotype(s, state);
    }
  }

  StatePaths dosage_mode(n), result;
  for (int i = 0; i < n; ++i) {
    for (int s = 0; s < kSamples; ++s) {
      const auto& p = calls.genotype[s * n + i];
      const int drawn_het = std::count_if(phase[i][s].begin(), phase[i][s].end(),
          [](int sign) { return sign != 0; });
      // Use the exact marginal for the number of heterozygous matches.
      // The draws estimate only the penalty for inconsistent orientations.
      const double hetero_cost = 1.0 - p[1]
          + kPathWeight * (1.0 - p[1] + static_cast<double>(drawn_het) / kDraws);
      costs[i][s] = {
          1.0 - p[0] + kPathWeight * (p[1] + 2.0 * p[2]),
          hetero_cost,
          hetero_cost,
          1.0 - p[2] + kPathWeight * (p[1] + 2.0 * p[0])};
    }

    double best = std::numeric_limits<double>::infinity();
    for (int state = 0; state < kStates; ++state) {
      double loss = 0.0;
      for (int s = 0; s < kSamples; ++s) {
        loss += 1.0 - calls.genotype[s * n + i][kDosage[diplotypes[state][s]]];
      }
      if (loss < best) {
        best = loss;
        dosage_mode[i] = state;
      }
    }
  }

  for (auto path : {model.mode, dosage_mode}) {
    SampleDraws overlap{};
    for (int i = 0; i < n; ++i) {
      for (int s = 0; s < kSamples; ++s) {
        const int sign = kPhase[diplotypes[path[i]][s]];
        for (int r = 0; r < kDraws; ++r) {
          overlap[s][r] += sign * phase[i][s][r];
        }
      }
    }

    // Best global chromosome matching subtracts the absolute signed overlap
    // from the mismatches of an orientation-averaged comparison.
    for (int sweep = 0; sweep < 8; ++sweep) {
      bool changed = false;
      for (int step = 0; step < n; ++step) {
        const int i = sweep % 2 == 0 ? step : n - 1 - step;
        auto local = costs[i];
        for (int s = 0; s < kSamples; ++s) {
          const int sign = kPhase[diplotypes[path[i]][s]];
          int zero = 0, oriented = 0;
          for (int r = 0; r < kDraws; ++r) {
            const int observed = phase[i][s][r];
            const int rest = overlap[s][r] - sign * observed;
            overlap[s][r] = rest;
            zero += (rest == 0) * (observed != 0);
            oriented += ((rest > 0) - (rest < 0)) * observed;
          }
          local[s][1] -= kPathWeight * (zero + oriented) / kDraws;
          local[s][2] -= kPathWeight * (zero - oriented) / kDraws;
        }

        const auto loss = [&](int state) {
          double sum = 0.0;
          for (int s = 0; s < kSamples; ++s) {
            sum += local[s][diplotypes[state][s]];
          }
          return sum;
        };
        int next = path[i];
        double minimum = loss(next);
        for (int state = 0; state < kStates; ++state) {
          const double candidate = loss(state);
          if (candidate < minimum - 1e-12) {
            minimum = candidate;
            next = state;
          }
        }
        changed |= next != path[i];
        path[i] = next;
        for (int s = 0; s < kSamples; ++s) {
          const int sign = kPhase[diplotypes[next][s]];
          for (int r = 0; r < kDraws; ++r) {
            overlap[s][r] += sign * phase[i][s][r];
          }
        }
      }
      if (!changed) {
        break;
      }
    }

    double loss = 0.0;
    for (int s = 0; s < kSamples; ++s) {
      for (int i = 0; i < n; ++i) {
        loss += costs[i][s][diplotypes[path[i]][s]];
      }
      int absolute = 0;
      for (int value : overlap[s]) {
        absolute += std::abs(value);
      }
      loss -= kPathWeight * absolute / kDraws;
    }
    if (loss < best_loss) {
      best_loss = loss;
      result = std::move(path);
    }
  }
  return result;
}

}  // namespace

std::vector<Pair> Graph::Evidence(const std::vector<Noise>& noise) {
  std::vector<Pair> result;
  if (noise.empty()) {
    return result;
  }
  const auto sequence = [&](std::uint32_t label) {
    std::string bases;
    for (auto* node = sequences_[label]; node; node = node->Successor(label)) {
      bases.push_back(static_cast<char>(decoder_[node->code]));
    }
    return bases;
  };

  const auto ref = sequence(0);
  const auto alt = sequence(1);
  result.reserve(noise.size());
  for (std::size_t i = 0; i < noise.size(); ++i) {
    const auto bases = sequence(i + 2);
    const double p = TemplateLikelihood(ref, bases, noise[i]);
    const double q = TemplateLikelihood(alt, bases, noise[i]);
    const double total = p + q;
    if (total > 0.0) {
      const double alias = noise[i].alias;
      result.push_back({(1.0 - alias) * (p / total) + alias * (q / total),
          alias * (p / total) + (1.0 - alias) * (q / total)});
    } else {
      result.push_back({0.5, 0.5});
    }
  }
  return result;
}

Calls Graph::Resolve(const std::vector<double>& freq, const std::vector<Fragment>& reads) {
  const int n = freq.size();
  const auto factors = ReadFactors(reads);
  std::vector<Posterior> models;
  models.reserve(4);
  for (int t = 0; t < 4; ++t) {
    models.emplace_back(Transmission{t / 2, t % 2}, n);
    models.back().Infer(freq, factors);
  }
  double maximum = -std::numeric_limits<double>::infinity();
  for (const auto& model : models) {
    maximum = std::max(maximum, model.log_mass);
  }
  if (!std::isfinite(maximum)) {
    // A zero likelihood for every family leaves only the population prior.
    return Resolve(freq, {});
  }

  Calls calls;
  calls.genotype.resize(kSamples * n);
  std::vector<Pair> phase(kSamples * n * (n - 1) / 2);
  std::array<double, 4> weights;
  for (int t = 0; t < 4; ++t) {
    weights[t] = std::exp(models[t].log_mass - maximum);
  }
  const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
  for (int t = 0; t < 4; ++t) {
    weights[t] /= total;
    if (weights[t] > 0.0) {
      AccumulateMarginals(models[t], weights[t], calls, phase);
    }
  }
  for (auto& triple : calls.genotype) {
    const double sum = std::accumulate(triple.begin(), triple.end(), 0.0);
    for (double& entry : triple) {
      entry /= sum;
    }
  }
  calls.cis.reserve(phase.size());
  for (const auto& pair : phase) {
    calls.cis.push_back(pair[0] > 0.0
        ? std::clamp(0.5 + 0.5 * (pair[1] / pair[0]), 0.0, 1.0) : 0.5);
  }

  const auto draws = DrawPhase(models, weights);
  double best_loss = std::numeric_limits<double>::infinity();
  calls.paths.fill(std::string(n, '0'));
  for (const auto& model : models) {
    const auto path = ChoosePaths(model, calls, draws, best_loss);
    if (path.empty()) {
      continue;
    }
    calls.paternal = model.transmission.paternal;
    calls.maternal = model.transmission.maternal;
    for (int i = 0; i < n; ++i) {
      for (int bit = 0; bit < 4; ++bit) {
        calls.paths[bit][i] = '0' + ((path[i] >> bit) & 1);
      }
    }
  }
  return calls;
}

}  // namespace spoa
