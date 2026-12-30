import torch
import vertex_labeling_util as vu
import v_optimizer

def expand(a):
    n=len(a['parent'])
    k=len(a['O'])
    A=torch.zeros((n,n),dtype=torch.float64)
    G=torch.zeros_like(A)
    A[a['parent'][1:],range(1,n)]=1.
    G[a['parent'][1:],range(1,n)]=torch.tensor(a['snv'][1:],dtype=torch.float64)/sum(a['snv'])
    nodes=vu.MigrationHistoryNodeCollection([vu.MigrationHistoryNode(i,[i]) for i in range(n)])
    return vu.full_adj_matrix_using_inferred_observed_clones(
        torch.tensor(a['U'],dtype=torch.float64),A,G,k,0.,nodes,list(range(k)))[:3]

def evaluate(group):
    trees=[expand(a) for a in group]
    organs=[torch.tensor(a['O'],dtype=torch.float64) for a in group]
    theta,panels=v_optimizer.infer(trees,organs)
    result=[]
    for (A,G,L),O,rows in zip(trees,organs,panels,strict=True):
        z=torch.tensor([v for v,w in rows])
        V=torch.cat([torch.nn.functional.one_hot(z,len(O)).transpose(1,2),
                     L.expand(len(rows),-1,-1)],dim=2).double()
        adj=(V@A)@V.transpose(1,2)
        adj.diagonal(dim1=1,dim2=2).zero_()
        m=vu.migration_number(adj)
        c=vu.comigration_number_approximation(adj)+vu.temporal(A,V)
        s=vu.seeding_site_number(adj)
        g=vu.genetic_distance_score(G,m,A,V,V.transpose(1,2))
        o=vu.organotropism_score(O,adj,torch.eye(len(O))[0],len(rows))
        result.append([rows,torch.stack([m,c,s,g,o],1).tolist()])
    return theta,result

def recurrences(a, labelings):
    A, G, L = expand(a)
    z = torch.tensor(labelings)
    V = torch.cat([torch.nn.functional.one_hot(z, len(a['O'])).transpose(1,2),
                   L.expand(len(z),-1,-1)], dim=2).double()
    return vu.temporal(A, V).tolist()
