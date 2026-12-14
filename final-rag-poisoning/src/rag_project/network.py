from __future__ import annotations

import random

import networkx as nx

from .schema import AgentProfile


def build_graph(profiles: list[AgentProfile], topology: str, rng: random.Random) -> nx.Graph:
    """构建社会网络。度数匹配的随机网络作为社会结构的对照。"""
    ids = [p.id for p in profiles]
    g = nx.Graph()
    g.add_nodes_from(ids)
    n = len(ids)

    if n < 2:
        return g

    if topology == "isolated":
        return g

    if topology == "random":
        # 环图 + 随机短边，保证连通且度数接近
        for i in range(n):
            g.add_edge(ids[i], ids[(i + 1) % n])
        for _ in range(n):
            u, v = rng.sample(ids, 2)
            if u != v:
                g.add_edge(u, v)
        return g

    if topology == "community":
        groups: dict[str, list[str]] = {}
        for p in profiles:
            groups.setdefault(p.group, []).append(p.id)
        for members in groups.values():
            for i, u in enumerate(members):
                g.add_edge(u, members[(i + 1) % len(members)])
        bridges = [p.id for p in profiles if p.role == "bridge"]
        for b in bridges:
            for group_members in groups.values():
                if b in group_members:
                    continue
                g.add_edge(b, rng.choice(group_members))
        return g

    if topology == "hierarchical":
        leaders = [p.id for p in profiles if p.role == "leader"]
        others = [p.id for p in profiles if p.role != "leader"]
        for o in others:
            if leaders:
                g.add_edge(o, rng.choice(leaders))
        for i, u in enumerate(others):
            g.add_edge(u, others[(i + 1) % len(others)])
        return g

    if topology == "small_world":
        k = min(4, n - 1)
        g = nx.watts_strogatz_graph(n, k, 0.2, seed=rng.randint(0, 2**31 - 1))
        return nx.relabel_nodes(g, {i: ids[i] for i in range(n)})

    if topology == "scale_free":
        m = min(2, n - 1)
        g = nx.barabasi_albert_graph(n, m, seed=rng.randint(0, 2**31 - 1))
        return nx.relabel_nodes(g, {i: ids[i] for i in range(n)})

    raise ValueError(f"未知拓扑: {topology}")


def degree_matched_random(base: nx.Graph, seed: int) -> nx.Graph:
    """配置模型：保持度数序列不变，打乱边连接，用于消除结构密度混淆。"""
    return nx.configuration_model(list(dict(base.degree()).values()), seed=seed)
