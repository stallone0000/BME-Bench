import torch

U_CUTOFF = 0.05
BINARY_ALPHA = 100.0

class MigrationHistoryNode:
    __slots__ = ['idx', 'label', 'is_witness', 'is_polytomy_resolver_node']
    def __init__(self, idx, label, is_witness=False, is_polytomy_resolver_node=False):
        self.idx = idx
        assert isinstance(label, list)
        label = [str(x) for x in label]
        self.label = label # list of mut names or ids
        self.is_witness = is_witness
        self.is_polytomy_resolver_node = is_polytomy_resolver_node

class MigrationHistoryNodeCollection:
    def __init__(self, mig_hist_nodes):
        idx_to_mig_hist_node = {}
        for node in mig_hist_nodes:
            idx_to_mig_hist_node[node.idx] = node
        self.idx_to_mig_hist_node = idx_to_mig_hist_node

    def get_node(self, idx):
        return self.idx_to_mig_hist_node[idx]

    def add_node(self, new_node):
        assert new_node.idx not in self.idx_to_mig_hist_node
        self.idx_to_mig_hist_node[new_node.idx] = new_node


def migration_number(site_adj):
    '''
    Args:
        - site_adj: sample_size x num_sites x num_sites matrix, where each num_sites x num_sites
        matrix has the number of migrations from site i to site j
    Returns:
        - migration number: number of total migrations between sites (no same site to same site migrations)
    '''
    site_adj_trace = torch.diagonal(site_adj, offset=0, dim1=1, dim2=2).sum(dim=1)
    m = torch.sum(site_adj, dim=(1, 2)) - site_adj_trace
    return m

def seeding_site_number(site_adj_no_diag):
    '''
    Args:
        - site_adj_no_diag: sample_size x num_sites x num_sites matrix, where each num_sites x num_sites
        matrix has the number of migrations from site i to site j, and no same site migrations are included
    Returns:
        - seeding site number: number of sites that have outgoing edges
    '''
    row_sums_site_adj = torch.sum(site_adj_no_diag, axis=2)
    # can only have a max of 1 for each site (it's either a seeding site or it's not)
    binarized_row_sums_site_adj = torch.sigmoid(BINARY_ALPHA * (2*row_sums_site_adj - 1)) # sigmoid for soft thresholding
    s = torch.sum(binarized_row_sums_site_adj, dim=(1))
    return s

def comigration_number_approximation(site_adj):
    '''
    Args:
        - site_adj: sample_size x num_sites x num_sites matrix, where each num_sites x num_sites
        matrix has the number of migrations from site i to site j
    Returns:
        - comigration number: an approximation of the comigration number that doesn't include a penalty for
        repeated temporal migrations which is expensive to compute
    '''
    binarized_site_adj = torch.sigmoid(BINARY_ALPHA * (2 * site_adj - 1))
    bin_site_trace = torch.diagonal(binarized_site_adj, offset=0, dim1=1, dim2=2).sum(dim=1)
    c = torch.sum(binarized_site_adj, dim=(1,2)) - bin_site_trace
    return c

def genetic_distance_score(G, m, A, V, VT):
    '''
    Args:
        - G: Matrix of genetic distances between internal nodes (shape: sample_size x num_internal_nodes x num_internal_nodes).
             Lower values indicate lower branch lengths, i.e. more genetically similar.
        - m: vector of migration numbers (length = sample_size)
        - A: Adjacency matrix (directed) of the full tree (sample_size x num_nodes x num_nodes)
        - V: Vertex labeling one-hot matrix (sample_size x num_sites x num_nodes)
        - VT: transpose of V
    Returns:
        - genetic distance score, for each sample in the first dimension
    '''
    g = torch.zeros(m.shape, device=A.device)

    if G != None:

        # Compute a penalty from genetic distance matrix
        adjusted_G = -torch.log(G+0.01)

        if A.is_sparse:
            bs = A.shape[0]
            site = V.argmax(dim=1) # (sample_size, num_nodes)
            A = A.coalesce()
            idx, vals = A.indices(), A.values()
            b, u, v = idx

            # Calculate if 2 nodes are in diff sites and there's an edge between them (i.e. there is a migration edge)
            is_migration = (site[b, u] != site[b, v]).float()
            gen_dist_penalty = vals * is_migration * adjusted_G[u, v]
            g = torch.zeros(bs, device=A.device)
            g.index_add_(0, b, gen_dist_penalty)
            g = g / m
        else:
            # Calculate if 2 nodes are in diff sites and there's an edge between them (i.e. there is a migration edge)
            X = VT @ V # 1 if two nodes are the same color
            R = torch.mul(A, (1-X)) # 1 if two nodes are the same color and there's an edge between them
            R = torch.mul(R, adjusted_G)
            g = torch.sum(R, dim=(1,2)) / m
    return g

def organotropism_score(O, site_adj_no_diag, p, bs):
    '''
    Args:
        - O: Array of frequencies with which the primary cancer type seeds site i (shape: num_anatomical_sites).
        - site_adj_no_diag: sample_size x num_sites x num_sites matrix, where each num_sites x num_sites
        matrix has the number of migrations from site i to site j, and no self loops
        - p: one-hot vector indicating site of the primary
        - bs: sample_size (number of samples)
    Returns:
        - organotropism score, for each sample in the first dimension
    '''
    o = torch.zeros(bs, device=site_adj_no_diag.device)
    if O != None:
        O = O.to(site_adj_no_diag.device)
        # the organotropism frequencies can only be used on the first
        # row, which is for the migrations from primary cancer site to
        # other metastatic sites (we don't have frequencies for every
        # site to site migration)
        prim_site_idx = torch.nonzero(p)[0][0]
        O = O.repeat(bs,1).reshape(bs, O.shape[0])
        adjusted_freqs = -torch.log(O+0.01)
        num_mig_from_prim = site_adj_no_diag[:,prim_site_idx,:]
        organ_penalty = torch.mul(num_mig_from_prim, adjusted_freqs)
        o = torch.sum(organ_penalty, dim=(1))/(torch.sum(num_mig_from_prim, dim=(1)))
    return o

def get_leaf_labels_from_U(U):

    U = U[:,1:] # don't include column for normal cells
    internal_node_idx_to_sites = {}
    for node_idx in range(U.shape[1]):
        for site_idx in range(U.shape[0]):
            node_U = U[site_idx,node_idx]
            if node_U > U_CUTOFF:
                if node_idx not in internal_node_idx_to_sites:
                    internal_node_idx_to_sites[node_idx] = []
                internal_node_idx_to_sites[node_idx].append(site_idx)

    return internal_node_idx_to_sites

def full_adj_matrix_from_internal_node_idx_to_sites_present(input_T, input_G, idx_to_sites_present,
                                                            num_sites, G_identical_clone_val,
                                                            node_collection, ordered_sites):
    '''
    All non-zero values of U represent extant clones (witness nodes of the full tree).
    For each of these non-zero values, we add an edge from parent clone to extant clone.
    '''
    num_leaves = sum(len(lst) for lst in idx_to_sites_present.values())
    full_adj = torch.nn.functional.pad(input=input_T, pad=(0, num_leaves, 0, num_leaves), mode='constant', value=0)
    witness_idx = input_T.shape[0]
    # Also add branch lengths (genetic distances) for the edges we're adding.
    # Since all of these edges we're adding represent genetically identical clones,
    # we are going to add a very small but non-zero value.
    full_G = torch.nn.functional.pad(input=input_G, pad=(0, num_leaves, 0, num_leaves), mode='constant', value=0) if input_G is not None else None

    leaf_labels = []
    # Iterate through the internal nodes that we want to attach witness nodes to
    for internal_node_idx in idx_to_sites_present:
        # Attach a leaf node for every site that this internal node is observed in
        for site in idx_to_sites_present[internal_node_idx]:
            full_adj[internal_node_idx, witness_idx] = 1
            label = node_collection.get_node(internal_node_idx).label + [ordered_sites[site]]
            leaf_node = MigrationHistoryNode(witness_idx, label, is_witness=True, is_polytomy_resolver_node=False)
            node_collection.add_node(leaf_node)
            if input_G is not None:
                full_G[internal_node_idx, witness_idx] = G_identical_clone_val
            witness_idx += 1
            leaf_labels.append(site)

    assert len(leaf_labels) !=0, f"No nodes present in any sites"

    # Anatomical site labels of the leaves
    L = torch.nn.functional.one_hot(torch.tensor(leaf_labels), num_classes=num_sites).T
    return full_adj, full_G, L, node_collection

def full_adj_matrix_using_inferred_observed_clones(U, input_T, input_G, num_sites, G_identical_clone_val,
                                                   node_collection, ordered_sites):
    '''
    Use inferred observed clones to fill out T and G by adding leaf nodes
    '''
    internal_node_idx_to_sites = get_leaf_labels_from_U(U)
    full_adj, full_G, L, node_collection = full_adj_matrix_from_internal_node_idx_to_sites_present(input_T, input_G, internal_node_idx_to_sites,
                                                                                                   num_sites, G_identical_clone_val,
                                                                                                   node_collection, ordered_sites)

    return full_adj, full_G, L, internal_node_idx_to_sites, node_collection

def repeat_n(x, n):
    '''
    Repeats tensor x 'n' times along the first axis, returning a tensor
    w/ dim (n, x.shape[0], x.shape[1])
    '''
    if n == 0:
        return x
    return x.repeat(n,1).reshape(n, x.shape[0], x.shape[1])

def path_matrix_dense(T, remove_self_loops=False):
    '''
    T is a numpy ndarray or tensor adjacency matrix (where Tij = 1 if there is a path from i to j)
    remove_self_loops: bool, whether to retain 1s on the diagonal

    Returns path matrix that tells us if path exists from node i to node j
    '''

    bs = 1 if len(T.shape) == 2 else T.shape[0]

    I = torch.eye(T.shape[1], device=T.device).repeat(bs, 1, 1)  # Repeat identity matrix along batch dimension

    B = torch.logical_or(T, I).int()  # Convert to int for more efficient matrix multiplication
    # Initialize path matrix with direct connections
    P = B.clone()

    # Floyd-Warshall algorithm
    for k in range(T.shape[1]):
        # Compute shortest paths including node k
        B = torch.logical_or(B, B[:, :, k].unsqueeze(2) & B[:, k, :].unsqueeze(1))
        # Update path matrix
        P |= B

    if remove_self_loops:
        P = torch.logical_xor(P, I.int())
    return P.squeeze(0) if len(T.shape) == 2 else P

def pareto_front(solutions, all_pars_metrics):
    """
    Args:
        - solutions: list of VertexLabelingSolutions of length n
        - all_pars_metrics: list of tuples with parsimony mentrics
        for (migration #, comigration #, seeding site #) of length n

    Returns:
        - a list of Pareto optimal parsimony metrics and VertexLabelingSolutions
    """

    # Start with an empty Pareto front
    pareto_front = []

    # Loop through each solution in the list
    for candidate_metric, soln in zip(all_pars_metrics, solutions):
        # Assume candidate is not dominated; check against all others
        if not any(all(other[0][i] <= candidate_metric[i] for i in range(len(candidate_metric))) and
                   any(other[0][i] < candidate_metric[i] for i in range(len(candidate_metric)))
                   for other in pareto_front):
            # If no one in the current Pareto front dominates the candidate, add it
            pareto_front.append((candidate_metric, soln))
            # Remove any from the pareto_front that is dominated by the new candidate
            pareto_front = [front for front in pareto_front if not all(candidate_metric[i] <= front[0][i] for i in range(len(candidate_metric))) or not any(candidate_metric[i] < front[0][i] for i in range(len(candidate_metric)))]

    pareto_metrics = [front[0] for front in pareto_front]
    pareto_solutions = [front[1] for front in pareto_front]
    return pareto_metrics, pareto_solutions

def stable_softmax(x):
    # Subtract the maximum value for numerical stability
    x_max, _ = torch.max(x, dim=0, keepdim=True)
    exp_x = torch.exp(x - x_max)
    return exp_x / torch.sum(exp_x, dim=0)

def temporal(A, V):
    """Count migration edges with a matching route strictly below them."""
    parents, children = A.nonzero(as_tuple=True)
    sites = V.argmax(dim=1)
    source = sites[:, parents]
    destination = sites[:, children]
    routes = source * V.shape[1] + destination

    # Build the strict ancestor relation by following the unique parent.
    parent_of = torch.full((A.shape[0],), -1, dtype=torch.long)
    parent_of[children] = parents
    ancestors = torch.zeros(A.shape, dtype=torch.bool)
    for node, parent in enumerate(parent_of.tolist()):
        if parent >= 0:
            ancestors[:, node] = ancestors[:, parent]
            ancestors[parent, node] = True
    below = ancestors[children[:, None], children]
    matching = (routes[:, :, None] == routes[:, None, :]) & below
    return ((source != destination) & matching.any(dim=2)).sum(dim=1)
