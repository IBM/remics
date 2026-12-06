_author__ = "Aritra Bose"
__copyright__ = "Copyright 2022, IBM Research"
__version__ = "0.1"
__maintainer__ = "Aritra Bose"
__email__ = "a.bose@ibm.com"
__status__ = "Development"

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
sns.set(color_codes=True)

from matplotlib.pyplot import figure
from itertools import combinations
import scipy.stats as stats
from operator import itemgetter

import networkx as nx
from networkx.algorithms import community
import os, time, warnings


def _incidence(groups):
    nodes = sorted({f for g in groups for f in g})
    pos = {v: i for i, v in enumerate(nodes)}
    M = np.zeros((len(groups), len(nodes)), dtype=np.int32)
    for r, g in enumerate(groups):
        M[r, [pos[f] for f in g]] = 1
    return nodes, M


def _sig_pairs(groups, fisher_p):
    """Pairs of features co-occurring in significant groups more often than expected.
    One-sided Fisher exact test (hypergeometric upper tail) on the 2x2 table of
    groups containing a / b; v0.1 used a two-sided test, which also linked pairs that
    avoid each other."""
    nodes, M = _incidence(groups)
    G = len(groups)
    C = M.T @ M                      # co-occurrence counts
    deg = np.diag(C).copy()
    iu = np.triu_indices(len(nodes), 1)
    nab = C[iu]
    ok = nab > 0
    a, b, nab = iu[0][ok], iu[1][ok], nab[ok]
    pv = stats.hypergeom.sf(nab - 1, G, deg[a], deg[b])
    keep = pv < fisher_p
    return pd.DataFrame({'v1': np.array(nodes)[a[keep]], 'v2': np.array(nodes)[b[keep]],
                         'pval': pv[keep], 'count': nab[keep]})


def get_network(rdscr_df, plot_flag, pvalues, community_flag=1, verbose=0,
                z_min=3, p_col='P', fisher_p=1e-2, stable='all', out_file=None):
    """
    Compute the network interactions from the cumulants.

    Parameters:
    -----------
    rdscr_df:
        Output of cumulants.get_cumulants with reset_index(): first column = group
        ('a&b&c'), plus Z and the column named by p_col.
    plot_flag:
        Plot the network with networkx (saved to CuNA_Network.png).
    pvalues:
        P-value cutoffs.  At each cutoff the groups with |Z| > z_min and p_col < cutoff are
        collected and feature pairs that co-occur significantly (one-sided Fisher p < fisher_p)
        become edges, weighted by the number of groups containing both.
    community_flag:
        Compute greedy-modularity communities.
    verbose:
        Print intermediate output.
    z_min:
        |Z| threshold (v0.1 hard-coded 3).
    p_col:
        Column used for the cutoffs ('P' as in v0.1, or 'Q' for BH q-values).
    stable:
        'all' keeps edges present at every cutoff (the documented behaviour; v0.1 code took
        the union); 'any' keeps the union.  A cutoff that no group passes is skipped with a
        warning instead of emptying the 'all' network: calibrated P-values have a floor of
        ~1/(number of simulated null groups), so a strict cutoff can be unreachable.
        Edge weights are the counts at the strictest cutoff that has the edge (cutoffs are
        sorted, so their order in `pvalues` does not matter).
    out_file:
        Optional CSV path for the edge list (v0.1 always wrote final_network.csv to the cwd).

    Returns:
    -----------
    graph_interactions, nodes, comm_df, node_rank_df
    """
    df = rdscr_df.dropna().copy()
    key = df.columns[0]
    per_cut, used = [], []
    for p_i in sorted(pvalues, reverse=True):
        filt = df.loc[(df['Z'].astype(float).abs() > z_min) & (df[p_col].astype(float) < p_i)]
        groups = [g.split('&') for g in filt[key] if '&' in g]
        if verbose == 1:
            print(f'---- cutoff {p_i}: {len(groups)} significant groups')
        if not groups:
            pmin = df.loc[df[key].str.contains('&', regex=False), p_col].astype(float).min()
            warnings.warn(f'CuNA: no group has |Z| > {z_min} and {p_col} < {p_i:g} (smallest '
                          f'{p_col} = {pmin:.3g}); this cutoff is ignored', stacklevel=2)
            continue
        e = _sig_pairs(groups, fisher_p)
        if verbose == 1:
            print(f'     {len(e)} interactions among {len(set(e.v1) | set(e.v2))} features')
        per_cut.append(e)
        used.append(p_i)

    empty = pd.DataFrame(columns=['v1', 'v2', 'pval', 'count'])
    if out_file is not None:
        (pd.concat([e.assign(cutoff=c) for e, c in zip(per_cut, used)]) if per_cut
         else empty.assign(cutoff=[])).to_csv(out_file)
    ekey = lambda e: set(zip(e.v1, e.v2))
    if stable == 'all':
        keep = set.intersection(*[ekey(e) for e in per_cut]) if per_cut else set()
    else:
        keep = set.union(*[ekey(e) for e in per_cut]) if per_cut else set()
    # weight = count at the strictest cutoff where the edge is present
    strict = pd.concat(per_cut[::-1]).drop_duplicates(['v1', 'v2']) if per_cut else empty
    mask = np.array([k in keep for k in zip(strict.v1, strict.v2)], dtype=bool)
    graph_interactions = strict.loc[mask].reset_index(drop=True)
    nodes = pd.unique(graph_interactions[['v1', 'v2']].values.ravel('K'))
    if verbose == 1:
        print(f'stable network: {len(graph_interactions)} edges, {len(nodes)} nodes')

    G = nx.from_pandas_edgelist(graph_interactions, 'v1', 'v2', edge_attr='count')
    if plot_flag == 1 and len(G):
        draw_network(G)
    comm_df = pd.DataFrame()
    if community_flag == 1 and len(G):
        comm_df = get_communities(G, verbose)
    node_rank_df = rank_nodes(G, list(G.nodes), verbose) if len(G) else pd.DataFrame(columns=['Node', 'Score'])
    return graph_interactions, nodes, comm_df, node_rank_df


def draw_network(G, out_file="CuNA_Network.png"):
    """Plot the networkx graph with edge width proportional to the count (weight)."""
    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=0)
    width = [d['count'] / 50 for _, _, d in G.edges(data=True)]
    nx.draw_networkx_nodes(G, pos, ax=ax)
    nx.draw_networkx_edges(G, pos, width=width, ax=ax, alpha=0.75)
    nx.draw_networkx_labels(G, pos, {v: v for v in G.nodes}, ax=ax)
    fig.savefig(out_file, dpi=600, bbox_inches='tight')
    plt.close(fig)


def get_communities(G, verbose=0):
    """Greedy-modularity communities (weight = count).  Returns a DataFrame, one row per
    community (padded with None)."""
    communities = community.greedy_modularity_communities(G, weight='count')
    if verbose == 1:
        print("The CuNA network has " + str(len(communities)) + " communities")
    community_dicts = {i: sorted(c) for i, c in enumerate(communities)}
    comm_df = pd.DataFrame.from_dict(community_dicts, orient='index')
    comm_df.index = ['Community' + str(i) for i in community_dicts]
    return comm_df


def _eigvec(H):
    """Leading eigenvector of the weighted adjacency matrix (dense; works for any size)."""
    nodes = list(H.nodes)
    A = nx.to_numpy_array(H, nodelist=nodes, weight='count')
    w, V = np.linalg.eigh(A)
    v = np.abs(V[:, -1])
    return dict(zip(nodes, v / np.linalg.norm(v)))


def _per_component(G, fn):
    out = {}
    for comp in nx.connected_components(G):
        H = G.subgraph(comp)
        if len(H) == 1:
            out.update({v: 0.0 for v in H})
        else:
            out.update(fn(H))
    return out


def rank_nodes(G, nodes, verbose=0):
    """
    Rank nodes by the mean of their ranks under degree, betweenness, eigenvector,
    information (current-flow closeness) centrality and VoteRank.
    v0.1 crashed on disconnected graphs (current-flow closeness / eigenvector centrality
    require a connected graph), used a node list from the last p-value cutoff, and returned
    the table unsorted.  Component-wise centralities are used here.
    """
    nodes = list(G.nodes)
    degree_dict = dict(G.degree(nodes))
    betweenness_dict = nx.betweenness_centrality(G, weight='count')
    eigenvector_dict = _per_component(G, _eigvec)
    info_dict = _per_component(G, lambda H: nx.current_flow_closeness_centrality(H, weight='count'))
    voterank_list = nx.voterank(G)

    ranks = {v: [] for v in nodes}
    for d in (degree_dict, betweenness_dict, eigenvector_dict, info_dict):
        for i, (v, _) in enumerate(sorted(d.items(), key=itemgetter(1), reverse=True)):
            ranks[v].append(i + 1)
    vr = {v: i + 1 for i, v in enumerate(voterank_list)}
    for v in nodes:
        ranks[v].append(vr.get(v, len(nodes)))      # nodes not elected rank last
    rankings = pd.DataFrame({'Node': nodes, 'Score': [np.mean(ranks[v]) for v in nodes]})
    rankings = rankings.sort_values('Score', ascending=True).reset_index(drop=True)
    if verbose == 1:
        print("Top 5 nodes in the graph")
        print(rankings[:5])
    return rankings
